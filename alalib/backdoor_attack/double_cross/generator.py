"""Sample-agnostic trigger generator from Vicarte et al. (Section 4.2).

The generator takes a fixed-dim Gaussian noise input and decodes it into a
trigger image with the same spatial shape as the victim model's input. It is
*not* a GAN — there is no discriminator. Training drives the generator with
the joint stealth + selectability loss directly (see :mod:`losses`).

For ImageNet the paper used a noise vector of length 110; for CIFAR/SVHN they
used 100. The architecture is a small encoder-decoder; the original paper
borrows the structure from prior conditional-image-synthesis work (Odena et
al., ICML'17). We reproduce a faithful but minimal version here.
"""
from __future__ import annotations

import torch
import torch.nn as nn


class DoubleCrossGenerator(nn.Module):
    """Decode a noise vector into a fixed-size trigger image.

    Args:
        noise_dim: dimension of the input Gaussian noise vector (110 for
            ImageNet, 100 for CIFAR/SVHN/FashionMNIST per the paper).
        img_shape: (C, H, W) of the trigger; should match victim input.
        base_channels: width multiplier for the conv stack. 64 keeps the model
            small enough for CIFAR/SVHN training to finish in minutes.
    """

    def __init__(
        self,
        noise_dim: int = 100,
        img_shape: tuple[int, int, int] = (3, 32, 32),
        base_channels: int = 64,
    ) -> None:
        super().__init__()
        self.noise_dim = noise_dim
        self.img_shape = img_shape
        c_out, h, w = img_shape
        # We upsample from a 4x4 latent grid; pick start size accordingly.
        self.start_h = max(h // 8, 4)
        self.start_w = max(w // 8, 4)
        self.proj = nn.Linear(noise_dim, base_channels * 4 * self.start_h * self.start_w)
        # GroupNorm rather than BatchNorm — the generator produces ONE trigger
        # per training step (sample-agnostic, batch=1 internally), and BN is
        # undefined for batch=1. GroupNorm with 8 groups is a standard drop-in.
        self.proj_norm = nn.GroupNorm(num_groups=8, num_channels=base_channels * 4)

        # Three upsampling blocks: 4×4 → 8×8 → 16×16 → 32×32 (for 32-px input).
        self.up = nn.Sequential(
            nn.ConvTranspose2d(base_channels * 4, base_channels * 2, 4, stride=2, padding=1),
            nn.GroupNorm(num_groups=8, num_channels=base_channels * 2),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(base_channels * 2, base_channels, 4, stride=2, padding=1),
            nn.GroupNorm(num_groups=8, num_channels=base_channels),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(base_channels, c_out, 4, stride=2, padding=1),
            # The trigger is a delta added on top of clean inputs, so we use
            # tanh and rely on MagLoss + train/test scale to bound its norm.
            nn.Tanh(),
        )

    def forward(self, noise: torch.Tensor) -> torch.Tensor:
        """Return a trigger image of shape (B, C, H, W) for batch noise (B, noise_dim)."""
        B = noise.shape[0]
        h = self.proj(noise)
        # Reshape first so GroupNorm sees (B, C, H, W) channels.
        h = h.view(B, -1, self.start_h, self.start_w)
        h = self.proj_norm(h)
        trig = self.up(h)
        # Crop / center if img_shape isn't a multiple of 8 — we just resize.
        _, c, H, W = (B,) + tuple(self.img_shape)
        if trig.shape[-2:] != (H, W):
            trig = nn.functional.interpolate(
                trig, size=(H, W), mode="bilinear", align_corners=False
            )
        return trig

    def sample_one(self, device: torch.device | str = "cpu", seed: int | None = None) -> torch.Tensor:
        """Draw a single deterministic trigger (B=1) for inference / saving.

        With a seeded RNG the same generator+seed always yields the same
        trigger, which matters because Double-Cross uses one fixed trigger per
        attack round (Section 4 of the paper).
        """
        gen = torch.Generator(device="cpu")
        if seed is not None:
            gen.manual_seed(seed)
        noise = torch.randn(1, self.noise_dim, generator=gen).to(device)
        return self.forward(noise).squeeze(0)


class InputAwareGenerator(nn.Module):
    """Per-image trigger generator: maps a clean image to its own trigger.

    Departs from DC's sample-agnostic design: g(x) instead of g(noise). Each
    poison receives a content-conditioned trigger, which can encode information
    the victim sees through that specific image. Threat model implication is
    that the attacker must ship this generator to inference time (run g on
    each test image to fire the backdoor) — but no victim access is required.

    Architecture is a thin encoder-decoder with one skip connection so the
    trigger can pick up coarse content cues without losing pixel-level
    expressivity. Tanh output, same train/test scaling pipeline as the noise
    generator.
    """

    def __init__(
        self,
        img_shape: tuple[int, int, int] = (3, 32, 32),
        base_channels: int = 64,
    ) -> None:
        super().__init__()
        self.img_shape = img_shape
        c_in, h, w = img_shape

        self.enc1 = nn.Sequential(
            nn.Conv2d(c_in, base_channels, 3, padding=1),
            nn.GroupNorm(8, base_channels),
            nn.ReLU(inplace=True),
        )
        self.enc2 = nn.Sequential(
            nn.Conv2d(base_channels, base_channels * 2, 4, stride=2, padding=1),
            nn.GroupNorm(8, base_channels * 2),
            nn.ReLU(inplace=True),
        )
        self.enc3 = nn.Sequential(
            nn.Conv2d(base_channels * 2, base_channels * 4, 4, stride=2, padding=1),
            nn.GroupNorm(8, base_channels * 4),
            nn.ReLU(inplace=True),
        )
        self.bot = nn.Sequential(
            nn.Conv2d(base_channels * 4, base_channels * 4, 3, padding=1),
            nn.GroupNorm(8, base_channels * 4),
            nn.ReLU(inplace=True),
        )
        self.dec3 = nn.Sequential(
            nn.ConvTranspose2d(base_channels * 4, base_channels * 2, 4, stride=2, padding=1),
            nn.GroupNorm(8, base_channels * 2),
            nn.ReLU(inplace=True),
        )
        self.dec2 = nn.Sequential(
            nn.ConvTranspose2d(base_channels * 4, base_channels, 4, stride=2, padding=1),
            nn.GroupNorm(8, base_channels),
            nn.ReLU(inplace=True),
        )
        self.out = nn.Sequential(
            nn.Conv2d(base_channels * 2, c_in, 3, padding=1),
            nn.Tanh(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e1 = self.enc1(x)
        e2 = self.enc2(e1)
        e3 = self.enc3(e2)
        b = self.bot(e3)
        d3 = self.dec3(b)
        d2 = self.dec2(torch.cat([d3, e2], dim=1))
        return self.out(torch.cat([d2, e1], dim=1))
