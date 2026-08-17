"""
Standalone evaluation / inference script.

Loads the trained NAFNet + learned SR model, runs inference on every image in
an input directory, and writes the restored high-resolution outputs to an
output directory. Runs without any manual edits.

Usage:
    python evaluate.py --input_dir  /path/to/test/NoisyLR \
                       --output_dir /path/to/restored_outputs \
                       --weights    ./model_weights/nafnet_sr_best.pt

Input images may be .npy arrays (grayscale, values in [0, 1]) or standard
image files (.png/.jpg/.tif). Outputs are written as .png by default, or as
.npy if --save_npy is passed. Large images are handled via overlapping-tile
inference so arbitrary input sizes work without running out of memory.
"""

import os
import argparse

import numpy as np
import torch
import torch.nn.functional as F

from model import RestorationModel

try:
    from PIL import Image
    HAVE_PIL = True
except ImportError:
    HAVE_PIL = False


# ============================================================
# Tile-based inference — robustness to arbitrary image sizes
# ============================================================
def tiled_inference(model, x, tile_size=64, overlap=8, scale=2):
    """Splits a large LR image into overlapping tiles, runs the model on each,
    and blends the overlaps with a linear-ramp weight to avoid seam artefacts.
    Falls back to a single direct pass when the image already fits in one tile.
    """
    B, C, H, W = x.shape
    if H <= tile_size and W <= tile_size:
        with torch.no_grad():
            return model(x)

    stride = tile_size - overlap
    out_H, out_W = H * scale, W * scale
    output = torch.zeros(B, C, out_H, out_W, device=x.device)
    weight = torch.zeros(B, C, out_H, out_W, device=x.device)

    ramp = torch.ones(tile_size * scale, device=x.device)
    if overlap > 0:
        ramp_len = overlap * scale
        lin = torch.linspace(0, 1, ramp_len, device=x.device)
        ramp[:ramp_len] = lin
        ramp[-ramp_len:] = lin.flip(0)
    tile_weight = ramp.view(1, 1, -1, 1) * ramp.view(1, 1, 1, -1)

    ys = list(range(0, H - tile_size + 1, stride))
    if not ys or ys[-1] != H - tile_size:
        ys.append(H - tile_size)
    xs = list(range(0, W - tile_size + 1, stride))
    if not xs or xs[-1] != W - tile_size:
        xs.append(W - tile_size)

    with torch.no_grad():
        for y in ys:
            for xw in xs:
                tile = x[:, :, y:y + tile_size, xw:xw + tile_size]
                hr_tile = model(tile)
                oy, ox = y * scale, xw * scale
                output[:, :, oy:oy + tile_size * scale, ox:ox + tile_size * scale] += hr_tile * tile_weight
                weight[:, :, oy:oy + tile_size * scale, ox:ox + tile_size * scale] += tile_weight

    return output / weight.clamp(min=1e-8)


# ============================================================
# I/O helpers
# ============================================================
IMAGE_EXTS = {'.png', '.jpg', '.jpeg', '.tif', '.tiff', '.bmp'}


def load_image(path):
    """Load a grayscale image as a float32 numpy array in [0, 1]."""
    ext = os.path.splitext(path)[1].lower()
    if ext == '.npy':
        arr = np.load(path).astype(np.float32)
    else:
        if not HAVE_PIL:
            raise RuntimeError("Pillow is required to read non-.npy images. "
                               "Install it with: pip install pillow")
        arr = np.asarray(Image.open(path).convert('L')).astype(np.float32) / 255.0
    return arr


def save_image(arr, path, save_npy=False):
    """Save a float32 [0, 1] array either as .npy or as an 8-bit .png."""
    if save_npy:
        np.save(path, arr.astype(np.float32))
    else:
        if not HAVE_PIL:
            raise RuntimeError("Pillow is required to write .png outputs. "
                               "Install it with: pip install pillow")
        img = np.clip(arr, 0, 1) * 255.0
        Image.fromarray(img.astype(np.uint8), mode='L').save(path)


def list_input_files(input_dir):
    files = []
    for f in sorted(os.listdir(input_dir)):
        ext = os.path.splitext(f)[1].lower()
        if ext == '.npy' or ext in IMAGE_EXTS:
            files.append(f)
    return files


# ============================================================
# Main
# ============================================================
def main(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print("Using device:", device)

    # ---- load model ----
    # weights_only=False: this is the user's own trusted checkpoint, and the
    # dict stores a couple of plain scalars alongside the state_dict.
    ckpt = torch.load(args.weights, map_location=device, weights_only=False)
    if isinstance(ckpt, dict) and 'model_state' in ckpt:
        state = ckpt['model_state']
        scale = ckpt.get('scale', args.scale)
    else:
        state = ckpt          # raw state_dict fallback
        scale = args.scale
    model = RestorationModel(scale=scale).to(device)
    model.load_state_dict(state)
    model.eval()
    print(f"Loaded weights from {args.weights}  (scale={scale})")

    os.makedirs(args.output_dir, exist_ok=True)
    files = list_input_files(args.input_dir)
    if not files:
        print(f"No input images found in {args.input_dir}")
        return
    print(f"Found {len(files)} input image(s). Writing outputs to {args.output_dir}")

    for i, fname in enumerate(files, 1):
        arr = load_image(os.path.join(args.input_dir, fname))
        x = torch.from_numpy(arr).unsqueeze(0).unsqueeze(0).to(device)

        hr = tiled_inference(model, x, tile_size=args.tile_size,
                             overlap=args.overlap, scale=scale)
        hr = hr.clamp(0, 1)[0, 0].cpu().numpy()

        stem = os.path.splitext(fname)[0]
        out_ext = '.npy' if args.save_npy else '.png'
        save_image(hr, os.path.join(args.output_dir, stem + out_ext), save_npy=args.save_npy)
        if i % 20 == 0 or i == len(files):
            print(f"  [{i}/{len(files)}] processed")

    print("Done.")


def parse_args():
    p = argparse.ArgumentParser(description="Run restoration inference on a directory of images")
    p.add_argument('--input_dir', type=str, required=True,
                   help="Directory of noisy low-resolution test images")
    p.add_argument('--output_dir', type=str, required=True,
                   help="Directory to write restored outputs")
    p.add_argument('--weights', type=str, default='./model_weights/nafnet_sr_best.pt',
                   help="Path to the trained model checkpoint")
    p.add_argument('--scale', type=int, default=2,
                   help="Upscaling factor (used only if not stored in checkpoint)")
    p.add_argument('--tile_size', type=int, default=64, help="LR tile size for tiled inference")
    p.add_argument('--overlap', type=int, default=8, help="LR tile overlap in pixels")
    p.add_argument('--save_npy', action='store_true',
                   help="Save outputs as .npy instead of .png")
    return p.parse_args()


if __name__ == '__main__':
    main(parse_args())
