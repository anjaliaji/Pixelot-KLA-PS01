"""
Training script — reproduces the full training process from scratch.

Trains the NAFNet denoiser + learned SR head end-to-end on paired
(NoisyLR, GT) .npy image data. Uses a composite loss (Charbonnier + SSIM +
gradient + VGG perceptual), mixed-precision training, OneCycleLR scheduling,
and early stopping on validation PSNR.

Usage:
    python train.py --data_root /path/to/train \
                    --checkpoint_dir ./model_weights \
                    --epochs 60 --batch_size 32

The data_root directory is expected to contain two subfolders:
    GT/        ground-truth high-resolution .npy images
    NoisyLR/   noisy low-resolution .npy images (same filenames as GT)
"""

import os
import time
import random
import argparse

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from pytorch_msssim import ssim
import torchvision.models as tv_models

from model import RestorationModel


# ============================================================
# Dataset
# ============================================================
class RestorationDataset(Dataset):
    """Paired (NoisyLR, GT) crops. During training, random crops with
    D4 augmentation (flips + 90-degree rotations); for validation, a
    deterministic centre crop and no augmentation.
    """

    def __init__(self, gt_dir, lr_dir, file_list, crop_size_lr=64, scale=2, augment=True):
        self.gt_dir = gt_dir
        self.lr_dir = lr_dir
        self.files = file_list
        self.crop_size_lr = crop_size_lr
        self.crop_size_gt = crop_size_lr * scale
        self.scale = scale
        self.augment = augment

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        fname = self.files[idx]
        gt = np.load(os.path.join(self.gt_dir, fname)).astype(np.float32)
        lr = np.load(os.path.join(self.lr_dir, fname)).astype(np.float32)

        h_lr, w_lr = lr.shape
        if h_lr > self.crop_size_lr:
            if self.augment:
                top = random.randint(0, h_lr - self.crop_size_lr)
                left = random.randint(0, w_lr - self.crop_size_lr)
            else:
                top = (h_lr - self.crop_size_lr) // 2   # deterministic centre crop
                left = (w_lr - self.crop_size_lr) // 2
        else:
            top, left = 0, 0

        lr_crop = lr[top:top + self.crop_size_lr, left:left + self.crop_size_lr]
        gt_top, gt_left = top * self.scale, left * self.scale
        gt_crop = gt[gt_top:gt_top + self.crop_size_gt, gt_left:gt_left + self.crop_size_gt]

        if self.augment:
            if random.random() < 0.5:
                lr_crop = np.fliplr(lr_crop).copy()
                gt_crop = np.fliplr(gt_crop).copy()
            if random.random() < 0.5:
                lr_crop = np.flipud(lr_crop).copy()
                gt_crop = np.flipud(gt_crop).copy()
            k = random.randint(0, 3)
            lr_crop = np.rot90(lr_crop, k).copy()
            gt_crop = np.rot90(gt_crop, k).copy()

        lr_t = torch.from_numpy(lr_crop).unsqueeze(0)
        gt_t = torch.from_numpy(gt_crop).unsqueeze(0)
        return lr_t, gt_t


# ============================================================
# Loss functions
# ============================================================
def gradient_loss(pred, target):
    """Penalises blurred edges by matching first-order spatial differences.
    Call on RAW (unclamped) predictions."""
    pdx = pred[:, :, :, 1:] - pred[:, :, :, :-1]
    pdy = pred[:, :, 1:, :] - pred[:, :, :-1, :]
    tdx = target[:, :, :, 1:] - target[:, :, :, :-1]
    tdy = target[:, :, 1:, :] - target[:, :, :-1, :]
    return F.l1_loss(pdx, tdx) + F.l1_loss(pdy, tdy)


def charbonnier_loss(pred, target, eps=1e-3):
    """Smoothed L1 — differentiable everywhere, less outlier-sensitive than L2."""
    return torch.mean(torch.sqrt((pred - target) ** 2 + eps ** 2))


class VGGPerceptualLoss(nn.Module):
    """Compares deep VGG16 feature activations rather than raw pixels, rewarding
    perceptually plausible texture. Grayscale input is replicated to 3 channels
    and normalised to ImageNet statistics before being fed to VGG."""

    def __init__(self, layer_idx=16):
        super().__init__()
        vgg = tv_models.vgg16(weights=tv_models.VGG16_Weights.DEFAULT).features[:layer_idx].eval()
        for p in vgg.parameters():
            p.requires_grad = False
        self.vgg = vgg
        self.register_buffer('mean', torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer('std', torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, pred, target):
        pred_c = pred.clamp(0, 1)
        pred_rgb = (pred_c.repeat(1, 3, 1, 1) - self.mean) / self.std
        target_rgb = (target.repeat(1, 3, 1, 1) - self.mean) / self.std
        return F.l1_loss(self.vgg(pred_rgb), self.vgg(target_rgb))


def make_loss(vgg_loss_fn, alpha_ssim=0.5, alpha_perceptual=0.1, alpha_grad=0.3):
    """Composite loss: Charbonnier + SSIM + gradient + VGG perceptual, computed
    against the ground truth. Call on RAW (unclamped) predictions — clamping
    before the loss zeroes gradients outside [0, 1] and can silently freeze
    training. SSIM alone is clamped since it requires inputs in [0, 1]."""

    def loss_fn(pred, target):
        charb = charbonnier_loss(pred, target)
        grad = gradient_loss(pred, target)
        s = 1 - ssim(pred.clamp(0, 1), target, data_range=1.0, size_average=True)
        perceptual = vgg_loss_fn(pred, target)
        return charb + alpha_ssim * s + alpha_grad * grad + alpha_perceptual * perceptual

    return loss_fn


def psnr(pred, target):
    mse = F.mse_loss(pred, target).item()
    return 100.0 if mse == 0 else 10 * np.log10(1.0 / mse)


# ============================================================
# Train / eval loop
# ============================================================
def train(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print("Using device:", device)
    if device.type == 'cuda':
        print("GPU:", torch.cuda.get_device_name(0))

    gt_dir = os.path.join(args.data_root, 'GT')
    lr_dir = os.path.join(args.data_root, 'NoisyLR')
    os.makedirs(args.checkpoint_dir, exist_ok=True)

    # ---- train / val split ----
    gt_files = sorted(os.listdir(gt_dir))
    random.seed(args.seed)
    random.shuffle(gt_files)
    n_val = int(len(gt_files) * args.val_frac)
    val_files = gt_files[:n_val]
    train_files = gt_files[n_val:]
    print(f"Train: {len(train_files)}  Val: {len(val_files)}")

    train_ds = RestorationDataset(gt_dir, lr_dir, train_files, crop_size_lr=args.crop_size, augment=True)
    val_ds = RestorationDataset(gt_dir, lr_dir, val_files, crop_size_lr=args.crop_size, augment=False)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              num_workers=args.num_workers, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                            num_workers=args.num_workers)

    # ---- model, loss, optimiser ----
    model = RestorationModel(scale=args.scale).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {n_params:,}")

    vgg_loss_fn = VGGPerceptualLoss().to(device)
    loss_fn = make_loss(vgg_loss_fn)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=args.lr, total_steps=args.epochs * len(train_loader),
        pct_start=0.1, anneal_strategy='cos',
    )
    scaler = torch.cuda.amp.GradScaler(enabled=(device.type == 'cuda'))

    best_psnr = -float('inf')
    patience_counter = 0
    ckpt_path = os.path.join(args.checkpoint_dir, 'nafnet_sr_best.pt')
    start = time.time()

    for epoch in range(args.epochs):
        model.train()
        ep_loss = 0.0
        for lr_b, gt_b in train_loader:
            lr_b, gt_b = lr_b.to(device), gt_b.to(device)
            optimizer.zero_grad()
            with torch.cuda.amp.autocast(enabled=(device.type == 'cuda')):
                hr_pred = model(lr_b)
                loss = loss_fn(hr_pred, gt_b)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()   # OneCycleLR steps per batch, not per epoch
            ep_loss += loss.item() * lr_b.size(0)
        ep_loss /= len(train_ds)

        model.eval()
        v_loss, v_psnr, n = 0.0, 0.0, 0
        with torch.no_grad():
            for lr_b, gt_b in val_loader:
                lr_b, gt_b = lr_b.to(device), gt_b.to(device)
                hr_pred = model(lr_b)
                hr_c = hr_pred.clamp(0, 1)
                v_loss += loss_fn(hr_pred, gt_b).item() * lr_b.size(0)
                v_psnr += psnr(hr_c, gt_b) * lr_b.size(0)
                n += lr_b.size(0)
        v_loss /= n
        v_psnr /= n
        print(f"  epoch {epoch + 1:2d}/{args.epochs}  train={ep_loss:.4f}  "
              f"val={v_loss:.4f}  PSNR={v_psnr:.2f}dB")

        if v_psnr > best_psnr:
            best_psnr = v_psnr
            patience_counter = 0
            torch.save({'model_state': model.state_dict(),
                        'scale': int(args.scale),
                        'best_psnr': float(best_psnr)}, ckpt_path)
        else:
            patience_counter += 1
            if patience_counter >= args.patience:
                print(f"  Early stopping at epoch {epoch + 1} — "
                      f"no improvement for {args.patience} epochs")
                break

    train_time = time.time() - start
    print(f"\nTotal training time: {train_time:.1f}s  |  best PSNR: {best_psnr:.2f}dB")
    print(f"Best checkpoint saved to: {ckpt_path}")


def parse_args():
    p = argparse.ArgumentParser(description="Train NAFNet + learned SR restoration model")
    p.add_argument('--data_root', type=str, required=True,
                   help="Directory containing GT/ and NoisyLR/ subfolders")
    p.add_argument('--checkpoint_dir', type=str, default='./model_weights',
                   help="Where to save the best checkpoint")
    p.add_argument('--epochs', type=int, default=60)
    p.add_argument('--batch_size', type=int, default=32)
    p.add_argument('--patience', type=int, default=8)
    p.add_argument('--lr', type=float, default=3e-4)
    p.add_argument('--crop_size', type=int, default=64, help="LR crop size")
    p.add_argument('--scale', type=int, default=2, help="Upscaling factor")
    p.add_argument('--val_frac', type=float, default=0.1)
    p.add_argument('--num_workers', type=int, default=2)
    p.add_argument('--seed', type=int, default=42)
    return p.parse_args()


if __name__ == '__main__':
    train(parse_args())
