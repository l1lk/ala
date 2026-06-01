"""Apply a trained Double-Cross generator's trigger to a batch of images.

Designed to plug into the existing ``alalib.backdoor_attack.utils`` trigger
framework. The trigger application object is stateless after construction
(the trigger pattern is fixed at load time) and behaves like the existing
``AddMaskPatchTrigger`` / ``sigTriggerAttack`` callables: ``trigger(x) → x'``.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import torch

from alalib.backdoor_attack.double_cross.generator import DoubleCrossGenerator


class DoubleCrossTrigger:
    """Pixel-additive trigger derived from a trained Double-Cross generator.

    The trigger is sampled once at construction (deterministically with
    ``trigger_seed``) so every call applies the *same* trigger — matching
    the paper's description that one universal trigger is used per attack
    round.

    Args:
        generator: trained :class:`DoubleCrossGenerator`.
        scale: multiplier applied to the raw trigger before adding (use the
            ``train_scale`` for retraining-side injection, ``test_scale`` for
            inference-side).
        trigger_seed: RNG seed used to sample the noise vector. Fixed across
            calls so the trigger is stable. Override per-experiment if you
            want to compare different generator samples.
        clip_range: optional ``(low, high)`` to clip the result; defaults to
            no clipping (the upstream ``clip_image(img, normalizer)`` in
            ``bd_attack_generate.py`` handles it).
    """

    def __init__(
        self,
        generator: DoubleCrossGenerator,
        scale: float,
        trigger_seed: int = 0,
        clip_range: tuple[float, float] | None = None,
    ) -> None:
        self.generator = generator.eval()
        for p in self.generator.parameters():
            p.requires_grad_(False)
        self.scale = float(scale)
        self.clip_range = clip_range
        # Sample the fixed trigger once. We move it to the same device as
        # input on the first call.
        gen = torch.Generator(device="cpu")
        gen.manual_seed(int(trigger_seed))
        noise = torch.randn(1, generator.noise_dim, generator=gen)
        with torch.no_grad():
            self._trigger_cpu = generator.cpu()(noise).squeeze(0)  # (C,H,W)
        self._trigger_dev_cache: dict[str, torch.Tensor] = {}

    def _trigger_on(self, device: torch.device) -> torch.Tensor:
        key = str(device)
        if key not in self._trigger_dev_cache:
            self._trigger_dev_cache[key] = self._trigger_cpu.to(device)
        return self._trigger_dev_cache[key]

    def __call__(self, x: torch.Tensor, *, target: Any = None, image_serial_id: Any = None) -> torch.Tensor:
        """Add the (scaled) trigger to ``x`` and return the triggered image(s).

        ``target`` and ``image_serial_id`` are accepted (and ignored) so this
        class is signature-compatible with the existing trigger callables in
        ``bd_attack_generate.py`` (which pass them positionally during
        batched application).
        """
        trig = self._trigger_on(x.device)
        if x.dim() == 3:  # single image
            out = x + self.scale * trig
        else:             # batch
            out = x + self.scale * trig.unsqueeze(0)
        if self.clip_range is not None:
            lo, hi = self.clip_range
            out = out.clamp(min=lo, max=hi)
        return out


def load_dc_trigger(
    ckpt_path: Path | str,
    scale: float | None = None,
    use_test_scale: bool = False,
    trigger_seed: int = 0,
    map_location: str | torch.device = "cpu",
) -> DoubleCrossTrigger:
    """Load a generator checkpoint saved by :func:`train.train_dc_generator`.

    Args:
        ckpt_path: path to the ``.pth`` saved by training.
        scale: explicit scale override; if None, picks ``train_scale`` (default)
            or ``test_scale`` (when ``use_test_scale=True``) from the checkpoint's
            stored config.
        use_test_scale: select test scale instead of train scale; ignored if
            ``scale`` is set explicitly.
        trigger_seed: passed to :class:`DoubleCrossTrigger`.
        map_location: torch device to load onto.
    """
    state = torch.load(str(ckpt_path), map_location=map_location)
    if not isinstance(state, dict) or "state_dict" not in state:
        raise ValueError(
            f"{ckpt_path} does not look like a DC generator checkpoint "
            "(expected dict with 'state_dict' / 'config' / 'img_shape')."
        )
    cfg = state.get("config", {})
    img_shape = tuple(state.get("img_shape", (3, 32, 32)))
    G = DoubleCrossGenerator(
        noise_dim=cfg.get("noise_dim", 100),
        img_shape=img_shape,
        base_channels=cfg.get("base_channels", 64),
    )
    G.load_state_dict(state["state_dict"])

    if scale is None:
        scale = cfg.get("test_scale" if use_test_scale else "train_scale", 1.0)

    return DoubleCrossTrigger(G, scale=scale, trigger_seed=trigger_seed)
