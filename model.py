"""
Model definition: NAFNet denoiser + learned super-resolution head.

This module is imported by BOTH train.py and evaluate.py so the two
never drift out of sync. It contains only the components used by the
final submitted model — a NAFNet-based denoiser operating at low
resolution, followed by a trainable PixelShuffle SR head for 2x upscaling.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# ============================================================
# NAFNet building blocks
# ============================================================
class SimpleGate(nn.Module):
    """Splits channels in half and multiplies the halves together —
    NAFNet's softmax-free, activation-free gating mechanism."""

    def forward(self, x):
        x1, x2 = x.chunk(2, dim=1)
        return x1 * x2


class NAFBlock(nn.Module):
    """A single Nonlinear Activation Free block.

    Two residual sub-blocks: a spatial/channel-mixing branch (1x1 -> depthwise
    3x3 -> SimpleGate -> simplified channel attention -> 1x1) and a feed-forward
    branch (1x1 -> SimpleGate -> 1x1). Learnable per-channel scales (beta, gamma)
    initialised to zero let each branch start as an identity mapping, which
    stabilises early training.
    """

    def __init__(self, ch, expand=2):
        super().__init__()
        hidden = ch * expand

        self.norm1 = nn.GroupNorm(1, ch)
        self.conv1 = nn.Conv2d(ch, hidden, 1)
        self.dwconv = nn.Conv2d(hidden, hidden, 3, padding=1, groups=hidden)
        self.sg1 = SimpleGate()
        self.sca = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(hidden // 2, hidden // 2, 1),
        )
        self.conv2 = nn.Conv2d(hidden // 2, ch, 1)

        self.norm2 = nn.GroupNorm(1, ch)
        self.conv3 = nn.Conv2d(ch, hidden, 1)
        self.sg2 = SimpleGate()
        self.conv4 = nn.Conv2d(hidden // 2, ch, 1)

        self.beta = nn.Parameter(torch.zeros(1, ch, 1, 1))
        self.gamma = nn.Parameter(torch.zeros(1, ch, 1, 1))

    def forward(self, x):
        y = self.norm1(x)
        y = self.conv1(y)
        y = self.dwconv(y)
        y = self.sg1(y)
        y = y * self.sca(y)
        y = self.conv2(y)
        x = x + y * self.beta

        y = self.norm2(x)
        y = self.conv3(y)
        y = self.sg2(y)
        y = self.conv4(y)
        x = x + y * self.gamma
        return x


class NAFNetDenoiser(nn.Module):
    """NAFNet-style denoiser operating at the input (low) resolution.

    A head conv lifts the single grayscale channel to `feat` features, a stack
    of NAFBlocks does the denoising work with a global residual connection, and
    a tail conv projects back to one channel. The final output is a residual
    correction added to the input (the network predicts the clean-noisy delta).
    """

    def __init__(self, in_ch=1, feat=48, n_blocks=6):
        super().__init__()
        self.head = nn.Conv2d(in_ch, feat, 3, padding=1)
        self.blocks = nn.Sequential(*[NAFBlock(feat) for _ in range(n_blocks)])
        self.body_conv = nn.Conv2d(feat, feat, 3, padding=1)
        self.tail = nn.Conv2d(feat, in_ch, 3, padding=1)

    def forward(self, x):
        f = self.head(x)
        r = f + self.body_conv(self.blocks(f))
        correction = self.tail(r)
        return x + correction


# ============================================================
# Learned super-resolution head
# ============================================================
class ResBlockSR(nn.Module):
    """Standard two-conv residual block used inside the SR head."""

    def __init__(self, ch):
        super().__init__()
        self.conv1 = nn.Conv2d(ch, ch, 3, padding=1)
        self.conv2 = nn.Conv2d(ch, ch, 3, padding=1)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x):
        res = self.act(self.conv1(x))
        res = self.conv2(res)
        return x + res


class LearnedSRHead(nn.Module):
    """Trainable super-resolution head: residual conv blocks followed by a
    PixelShuffle upsampler. Unlike fixed bicubic interpolation, this can learn
    to synthesise plausible high-frequency detail during upscaling.
    """

    def __init__(self, in_ch=1, feat=48, n_blocks=4, scale=2):
        super().__init__()
        self.head = nn.Conv2d(in_ch, feat, 3, padding=1)
        self.body = nn.Sequential(*[ResBlockSR(feat) for _ in range(n_blocks)])
        self.body_conv = nn.Conv2d(feat, feat, 3, padding=1)
        self.upsample = nn.Sequential(
            nn.Conv2d(feat, feat * scale * scale, 3, padding=1),
            nn.PixelShuffle(scale),
            nn.ReLU(inplace=True),
        )
        self.tail = nn.Conv2d(feat, in_ch, 3, padding=1)

    def forward(self, x):
        f = self.head(x)
        r = self.body(f)
        r = self.body_conv(r)
        f = f + r
        up = self.upsample(f)
        return self.tail(up)


# ============================================================
# Full restoration model: denoise (LR) -> learned upsample (HR)
# ============================================================
class RestorationModel(nn.Module):
    """End-to-end restoration pipeline.

    The NAFNet denoiser cleans the noisy low-resolution input, and the learned
    SR head upsamples the denoised result by `scale`. forward() returns the
    high-resolution prediction; the intermediate denoised LR image is available
    via forward_with_intermediate() for visualisation.
    """

    def __init__(self, in_ch=1, feat=48, n_blocks=6, scale=2):
        super().__init__()
        self.scale = scale
        self.denoiser = NAFNetDenoiser(in_ch=in_ch, feat=feat, n_blocks=n_blocks)
        self.sr_head = LearnedSRHead(in_ch=in_ch, scale=scale)

    def forward(self, x):
        denoised_lr = self.denoiser(x)
        hr = self.sr_head(denoised_lr)
        return hr

    def forward_with_intermediate(self, x):
        denoised_lr = self.denoiser(x)
        hr = self.sr_head(denoised_lr)
        return hr, denoised_lr
