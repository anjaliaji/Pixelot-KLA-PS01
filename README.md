# Image Restoration — NAFNet Denoiser + Learned Super-Resolution

Restores noisy, low-resolution grayscale images by denoising at the input
resolution with a [NAFNet](https://arxiv.org/abs/2204.04676)-style network,
then upscaling 2× with a trainable PixelShuffle super-resolution head. The two
stages are trained jointly end-to-end.

The model has roughly **0.4M parameters**, making inference fast and lightweight.

---

## Repository contents

| File | Purpose |
|------|---------|
| `model.py` | Model definition (NAFNet denoiser + learned SR head). Imported by both training and evaluation so they never drift. |
| `train.py` | Reproduces the full training process from scratch. |
| `evaluate.py` | **Standalone** inference script: input dir → output dir. |
| `model_weights/nafnet_sr_best.pt` | Trained model checkpoint. |
| `restored_test_outputs/` | Model outputs on the test set. |
| `requirements.txt` | Pinned dependencies. |

---

## Setup

Clone the repository and install dependencies (Python 3.9+ recommended):

```bash
git clone <YOUR_REPO_URL>
cd <YOUR_REPO_NAME>
python -m venv venv && source venv/bin/activate   # optional but recommended
pip install -r requirements.txt
```

If the trained weights are hosted externally (Git LFS / Google Drive) rather
than committed directly, download `nafnet_sr_best.pt` and place it in
`model_weights/` before running inference.

---

## Running inference (evaluation)

The evaluation script takes a directory of noisy low-resolution test images and
writes the restored high-resolution outputs to an output directory. It runs
without any manual edits:

```bash
python evaluate.py \
    --input_dir  /path/to/test/images \
    --output_dir /path/to/restored_outputs \
    --weights    ./model_weights/nafnet_sr_best.pt
```

**Inputs** may be `.npy` arrays (grayscale, values in `[0, 1]`) or standard
image files (`.png`, `.jpg`, `.tif`, ...). **Outputs** are written as `.png` by
default; pass `--save_npy` to write `.npy` instead. Output filenames match the
inputs (extension aside).

Large or non-square images are handled automatically via overlapping-tile
inference, so arbitrary input sizes work without exhausting memory.

Useful options:

| Flag | Default | Description |
|------|---------|-------------|
| `--save_npy` | off | Save outputs as `.npy` instead of `.png`. |
| `--tile_size` | `64` | LR tile size for tiled inference. |
| `--overlap` | `8` | Tile overlap (pixels) to avoid seams. |
| `--scale` | `2` | Upscale factor (auto-read from the checkpoint when present). |

---

## Reproducing training

The training data directory must contain two subfolders with matching
filenames:

```
train/
├── GT/         # ground-truth high-resolution .npy images
└── NoisyLR/    # noisy low-resolution .npy images
```

Then run:

```bash
python train.py \
    --data_root      /path/to/train \
    --checkpoint_dir ./model_weights \
    --epochs 60 \
    --batch_size 32
```

Training uses a 90/10 train/validation split (fixed seed), mixed-precision
(AMP), a OneCycleLR schedule, gradient clipping, and early stopping on
validation PSNR. The best checkpoint (highest validation PSNR) is saved to
`--checkpoint_dir/nafnet_sr_best.pt`.

Key training arguments (`python train.py --help` for the full list):

| Flag | Default | Description |
|------|---------|-------------|
| `--epochs` | `60` | Maximum epochs. |
| `--batch_size` | `32` | Batch size. |
| `--patience` | `8` | Early-stopping patience (epochs). |
| `--lr` | `3e-4` | Max learning rate for OneCycleLR. |
| `--crop_size` | `64` | LR crop size (GT crop = `crop_size × scale`). |
| `--scale` | `2` | Upscale factor. |
| `--val_frac` | `0.1` | Fraction held out for validation. |
| `--seed` | `42` | Split / augmentation seed. |

---

## Method overview

**Denoiser (at low resolution).** A NAFNet-style network: a head convolution
lifts the grayscale input to feature space, a stack of NAFBlocks does the
denoising with a global residual connection, and a tail projects back to one
channel as a residual correction added to the input. NAFBlocks use a
SimpleGate (channel-split multiplication) instead of activations and a
simplified channel-attention module, with zero-initialised learnable scales so
each block starts near identity for stable training.

**Super-resolution head.** The denoised low-resolution image is upscaled by a
trainable head: residual conv blocks followed by a PixelShuffle upsampler.
Because it is learned rather than fixed interpolation, it can synthesise
plausible high-frequency detail.

**Training loss.** A composite of Charbonnier (robust L1), SSIM, a gradient
(edge) term, and a VGG16 perceptual term — balancing pixel accuracy, structural
similarity, sharp edges, and perceptual texture quality.

---

## Notes for reviewers

- `evaluate.py` and `train.py` both import the single source-of-truth model in
  `model.py`, so the evaluation model matches the trained model exactly.
- The checkpoint stores the upscale factor, so `evaluate.py` configures the
  model correctly without extra flags.
- The first `train.py` run downloads pretrained VGG16 weights (for the
  perceptual loss) via `torchvision`; this requires internet access. Inference
  with `evaluate.py` needs no such download.
