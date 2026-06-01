"""DISTS (Deep Image Structure and Texture Similarity) — Ding et al. 2020.

Vendored single-file implementation, adapted from
https://github.com/dingkeyan93/DISTS_pytorch (MIT). Returns a scalar in [0, 1]
per (x, y) pair where 0 = identical. Computes per-sample distance over
ImageNet-pretrained VGG16 features, comparing both structure (texture/mean)
and structure (correlation) terms. Unlike LPIPS, DISTS is texture-aware:
two patches with the same texture distribution but different pixel arrangement
score as similar — which is the wrong direction for our use case, until you
realize we want to penalize trigger patterns that LPIPS rates as similar to
clean (those weavy patterns); DISTS rates them differently because the texture
statistics shift.

Inputs are [0, 1] RGB tensors of shape (B, 3, H, W). The class handles its
own ImageNet normalization internally.
"""
from __future__ import annotations

import torch
import torch.nn as nn
from torchvision import models


class DISTS(nn.Module):
    def __init__(self, load_weights: bool = True) -> None:
        super().__init__()
        # VGG16 features are the standard backbone in the original paper.
        # We pull intermediate activations after each pooling block.
        vgg = models.vgg16(weights=models.VGG16_Weights.IMAGENET1K_V1).features
        self.stage1 = nn.Sequential(*list(vgg)[:4])     # 64
        self.stage2 = nn.Sequential(*list(vgg)[4:9])    # 128
        self.stage3 = nn.Sequential(*list(vgg)[9:16])   # 256
        self.stage4 = nn.Sequential(*list(vgg)[16:23])  # 512
        self.stage5 = nn.Sequential(*list(vgg)[23:30])  # 512
        for p in self.parameters():
            p.requires_grad_(False)

        # Channel counts per stage (3 for input pixel-level + 5 VGG stages).
        self.channels = [3, 64, 128, 256, 512, 512]
        # Learnable mixing weights from the paper. We initialize them uniformly
        # so the "untrained" DISTS still measures something sensible; in the
        # released checkpoint they are trained to match human ratings on KADID.
        # For our purposes (regularizer, not metric) uniform initialization is
        # fine and we avoid a download.
        # alpha and beta jointly sum to 1 (each sums to 0.5) so that the score
        # 1 - dist1 - dist2 = 0 for identical inputs and > 0 otherwise.
        self.alpha = nn.Parameter(torch.ones(1, sum(self.channels), 1, 1) / (2 * sum(self.channels)))
        self.beta  = nn.Parameter(torch.ones(1, sum(self.channels), 1, 1) / (2 * sum(self.channels)))
        self.alpha.requires_grad_(False)
        self.beta.requires_grad_(False)
        # ImageNet normalization stats (DISTS preprocesses inputs this way).
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std",  torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def _features(self, x: torch.Tensor) -> list[torch.Tensor]:
        x = (x - self.mean) / self.std
        h1 = self.stage1(x)
        h2 = self.stage2(h1)
        h3 = self.stage3(h2)
        h4 = self.stage4(h3)
        h5 = self.stage5(h4)
        return [x, h1, h2, h3, h4, h5]

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """x, y: (B, 3, H, W) in [0, 1]. Returns (B, 1) distance."""
        feats_x = self._features(x)
        feats_y = self._features(y)
        dist1 = 0.0  # structure (mean) — eq.7 in paper
        dist2 = 0.0  # texture (correlation) — eq.8
        eps = 1e-6
        c1, c2 = 1e-6, 1e-6
        a_split = torch.split(self.alpha, self.channels, dim=1)
        b_split = torch.split(self.beta,  self.channels, dim=1)
        for k in range(len(self.channels)):
            x_k = feats_x[k]
            y_k = feats_y[k]
            x_mean = x_k.mean([2, 3], keepdim=True)
            y_mean = y_k.mean([2, 3], keepdim=True)
            S1 = (2 * x_mean * y_mean + c1) / (x_mean ** 2 + y_mean ** 2 + c1)
            dist1 = dist1 + (a_split[k] * S1).sum([1, 2, 3], keepdim=True)
            x_var = ((x_k - x_mean) ** 2).mean([2, 3], keepdim=True)
            y_var = ((y_k - y_mean) ** 2).mean([2, 3], keepdim=True)
            xy_cov = ((x_k - x_mean) * (y_k - y_mean)).mean([2, 3], keepdim=True)
            S2 = (2 * xy_cov + c2) / (x_var + y_var + c2)
            dist2 = dist2 + (b_split[k] * S2).sum([1, 2, 3], keepdim=True)
        score = 1.0 - (dist1 + dist2).squeeze()
        return score
