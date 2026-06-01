"""Post-generator trigger constraints for stealth-aware DC triggers.

Applied AFTER ``G(noise)`` produces a raw trigger, BEFORE MagLoss and the
selectability loss see it. The MagLoss budget therefore constrains the
*post-constraint* trigger, not the raw generator output — meaning the
generator learns to put energy where the constraint allows it.

Two variants:
    - ``highpass``: zero out FFT coefficients within radius ``cutoff_freq`` of DC.
      Generator output keeps only high-frequency content. Goal: large L2 budget
      can be spent on frequencies humans perceive less sharply.
    - ``patch``: keep only a ``patch_size × patch_size`` window in the chosen
      corner; zero everywhere else. Generator output is concentrated spatially
      with per-pixel amplitudes that can be high but only inside the patch.

Both transforms are differentiable so the generator gets useful gradient.
The transform params are saved into the generator checkpoint config so that
loaders (e.g. ``pgd_image_optimize.load_trigger_dc``) re-apply the SAME
transform when sampling a trigger at inference / poison-construction time.
"""
from __future__ import annotations
from typing import Optional, Dict, Any
import torch


def _highpass_mask(H: int, W: int, cutoff_freq: float, device) -> torch.Tensor:
    """fftshift-style mask: 0 inside radius cutoff_freq from center, 1 outside."""
    yy, xx = torch.meshgrid(
        torch.arange(H, device=device),
        torch.arange(W, device=device),
        indexing="ij",
    )
    cy, cx = H // 2, W // 2
    dist = torch.sqrt(((yy - cy) ** 2 + (xx - cx) ** 2).float())
    return (dist > cutoff_freq).float()


def apply_highpass(trigger: torch.Tensor, cutoff_freq: float) -> torch.Tensor:
    """2D FFT high-pass per channel. Zero out coeffs within ``cutoff_freq`` of DC.

    Input/output shape (..., C, H, W). Differentiable.
    """
    H, W = trigger.shape[-2], trigger.shape[-1]
    fft = torch.fft.fft2(trigger, dim=(-2, -1))
    fft_shifted = torch.fft.fftshift(fft, dim=(-2, -1))
    mask = _highpass_mask(H, W, cutoff_freq, trigger.device)
    fft_shifted = fft_shifted * mask
    fft_unshifted = torch.fft.ifftshift(fft_shifted, dim=(-2, -1))
    out = torch.fft.ifft2(fft_unshifted, dim=(-2, -1)).real
    return out


def _patch_mask(H: int, W: int, patch_size: int, position: str, device) -> torch.Tensor:
    m = torch.zeros(1, 1, H, W, device=device)
    s = patch_size
    if position == "bottom_right":
        m[..., H - s:H, W - s:W] = 1.0
    elif position == "bottom_left":
        m[..., H - s:H, :s] = 1.0
    elif position == "top_right":
        m[..., :s, W - s:W] = 1.0
    elif position == "top_left":
        m[..., :s, :s] = 1.0
    elif position == "center":
        oy, ox = (H - s) // 2, (W - s) // 2
        m[..., oy:oy + s, ox:ox + s] = 1.0
    else:
        raise ValueError(f"unknown patch position: {position!r}")
    return m


def apply_patch(trigger: torch.Tensor, patch_size: int, position: str = "bottom_right"
                ) -> torch.Tensor:
    """Zero everything outside a ``patch_size × patch_size`` corner window."""
    H, W = trigger.shape[-2], trigger.shape[-1]
    m = _patch_mask(H, W, patch_size, position, trigger.device)
    return trigger * m


def apply_constraint(trigger: torch.Tensor, params: Optional[Dict[str, Any]]) -> torch.Tensor:
    """Dispatch on params['kind']: 'none'/None → identity, 'highpass', or 'patch'."""
    if params is None:
        return trigger
    kind = params.get("kind", "none")
    if kind == "none":
        return trigger
    if kind == "highpass":
        return apply_highpass(trigger, cutoff_freq=float(params["cutoff_freq"]))
    if kind == "patch":
        return apply_patch(
            trigger,
            patch_size=int(params["patch_size"]),
            position=params.get("position", "bottom_right"),
        )
    raise ValueError(f"unknown trigger constraint kind: {kind!r}")
