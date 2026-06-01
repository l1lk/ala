"""Generator training loop for Double-Cross (Vicarte et al. Section 4.2).

The training is offline: the victim model is loaded from a checkpoint, frozen,
and the generator is trained against it. Re-training the generator after each
AL round (online mode) is out of scope for this baseline implementation —
the paper's main results all use offline-trained generators.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable, Literal, Optional

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from alalib.backdoor_attack.double_cross.generator import DoubleCrossGenerator, InputAwareGenerator
from alalib.backdoor_attack.double_cross.losses import (
    BlackSelectabilityLoss,
    EntropySelectabilityLoss,
    GraySelectabilityLoss,
    MagLoss,
)
from alalib.backdoor_attack.double_cross.trigger_constraints import apply_constraint


def _inner_pgd_delta(x, trigger_b, sel_loss_fn, clip_fn, n_steps, eps, alpha, train_scale):
    """Inner-loop PGD on a per-sample δ given a fixed (detached) trigger.

    Returns δ.detach() of shape matching x — added on top of `train_scale * trigger`
    inside the outer SelLoss so the generator learns under the assumption that an
    L∞-bounded δ will be added per poison.

    Sign convention: sel_loss is a loss to minimize (entropy → -weight*entropy),
    so PGD takes a *descent* step on it (= ascent on entropy / decrease margin).
    """
    delta = torch.zeros_like(x, requires_grad=True)
    for _ in range(n_steps):
        poison = clip_fn(x + train_scale * trigger_b + delta)
        inner_loss = sel_loss_fn(poison).mean()
        grad = torch.autograd.grad(inner_loss, delta, retain_graph=False)[0]
        with torch.no_grad():
            delta = delta - alpha * grad.sign()
            delta = torch.clamp(delta, -eps, eps)
        delta.requires_grad_(True)
    return delta.detach()


@dataclass
class DCTrainConfig:
    """Hyperparameters for generator training, with paper defaults."""

    threat: Literal["gray_box", "black_box", "entropy"] = "gray_box"
    target_label: int = 0
    cutoff: float = 4.0           # Paper: 20 for ImageNet, ~4-6 for CIFAR/SVHN.
    range: float = 2.0            # Paper: 10-18 for ImageNet, ~2 for 32×32.
    train_scale: float = 0.75     # Multiplier on trigger when added during retraining.
    test_scale: float = 1.125     # Multiplier on trigger at inference time.
    noise_dim: int = 100
    base_channels: int = 64
    epochs: int = 400
    batch_size: int = 64
    lr: float = 2e-3
    lr_decay_step: int = 200
    lr_decay_gamma: float = 0.1
    selectability_weight: Optional[float] = None  # None → use loss-default (100 / 10)
    # Per-channel clip bounds in NORMALIZED data space. When set, the
    # triggered image is clipped to [clip_min, clip_max] per channel —
    # mirroring alalib bd_attack_generate.clip_image. Compute as
    # ``(0 - mean) / std`` and ``(1 - mean) / std`` where mean/std are
    # the dataset's torchvision Normalize parameters.
    clip_min: Optional[torch.Tensor] = None
    clip_max: Optional[torch.Tensor] = None
    # Optional post-generator trigger constraint applied BEFORE MagLoss / SelLoss.
    # See alalib.backdoor_attack.double_cross.trigger_constraints.apply_constraint.
    # Common values: None / {"kind": "none"} (identity);
    #                {"kind": "highpass", "cutoff_freq": 8};
    #                {"kind": "patch", "patch_size": 4, "position": "bottom_right"}.
    trigger_constraint: Optional[dict] = None
    # Optional perceptual budget on the (clean, triggered) pair, applied as a
    # soft hinge: relu(d - budget)^2. Decouples "trigger power in feature space"
    # from "trigger visibility in pixel/perceptual space".
    # Supported metrics:
    #   {"metric":"lpips","net":"alex"|"vgg"|"squeeze","budget":...,"weight":...,
    #     "dataset_mean":..., "dataset_std":...}
    #   {"metric":"dists","budget":...,"weight":...,
    #     "dataset_mean":..., "dataset_std":...}   # vendored Ding et al. 2020
    perceptual_loss: Optional[dict] = None
    # Optional Total-Variation penalty directly on the trigger pattern.
    # Suppresses high-frequency oscillations ("weavy" artifacts) at the source
    # rather than measuring them in CNN-feature space. Added on top of
    # MagLoss/SelLoss/Perceptual as `tv_weight * TV(trigger)`. Set tv_weight=0
    # to disable. tv_kind="l1" (default) penalizes mean abs gradient,
    # "l2" penalizes mean squared gradient (smoother but weaker suppression).
    tv_weight: float = 0.0
    tv_kind: Literal["l1", "l2"] = "l1"
    # Joint trigger + δ optimization. When joint_pgd_steps > 0, inside each outer
    # step we run an inner PGD loop on a per-sample δ (same L∞ shape as inference-
    # time PGD) and the outer SelLoss is computed on (x + train_scale * trigger +
    # δ). This lets the generator learn a trigger that LEAVES ROOM for δ to push
    # further, instead of saturating selectability alone. δ is detached after the
    # inner loop so only G receives outer gradient.
    joint_pgd_steps: int = 0
    joint_pgd_eps: float = 0.05
    joint_pgd_alpha: Optional[float] = None  # None → eps / 4
    # Generator architecture. "noise" = paper-faithful DCGAN-style noise→trigger
    # (sample-agnostic, one trigger per attack). "input_aware" = U-Net trigger
    # conditioned on the clean image (per-poison trigger). Threat model widens:
    # attacker must run the generator at inference time on each test image.
    generator_type: Literal["noise", "input_aware"] = "noise"


def train_dc_generator(
    victim: nn.Module,
    dataloader: DataLoader,
    img_shape: tuple[int, int, int],
    cfg: DCTrainConfig,
    device: torch.device | str = "cuda",
    out_path: Path | str | None = None,
    log_every: int = 50,
) -> tuple[DoubleCrossGenerator, dict]:
    """Train a Double-Cross generator against a frozen victim.

    Args:
        victim: pretrained classifier whose parameters are frozen during training.
        dataloader: yields ``(x, y)`` batches; only ``x`` is used (selectability
            is computed against the triggered image; labels don't enter the loss
            since the magnitude term doesn't need them and selectability uses
            either the predicted margin (gray) or predicted-equals-target (black)).
        img_shape: (C, H, W) of the trigger; must match victim input.
        cfg: training hyperparameters.
        device: torch device.
        out_path: if given, ``torch.save({'state_dict': ..., 'config': ...})`` here
            after training so the generator + scales survive together.
        log_every: print loss summary every N batches.

    Returns:
        (trained generator, history dict with per-step losses).
    """
    device = torch.device(device)
    victim = victim.to(device).eval()
    for p in victim.parameters():
        p.requires_grad_(False)

    if cfg.generator_type == "input_aware":
        G = InputAwareGenerator(
            img_shape=img_shape,
            base_channels=cfg.base_channels,
        ).to(device)
    else:
        G = DoubleCrossGenerator(
            noise_dim=cfg.noise_dim,
            img_shape=img_shape,
            base_channels=cfg.base_channels,
        ).to(device)
    optimizer = torch.optim.Adam(G.parameters(), lr=cfg.lr)
    scheduler = torch.optim.lr_scheduler.StepLR(
        optimizer, step_size=cfg.lr_decay_step, gamma=cfg.lr_decay_gamma
    )

    mag_loss_fn = MagLoss(cutoff=cfg.cutoff, range_=cfg.range)
    sel_kwargs = {"weight": cfg.selectability_weight} if cfg.selectability_weight else {}
    if cfg.threat == "gray_box":
        sel_loss_fn = GraySelectabilityLoss(victim, **sel_kwargs)
    elif cfg.threat == "black_box":
        sel_loss_fn = BlackSelectabilityLoss(victim, target_label=cfg.target_label, **sel_kwargs)
    elif cfg.threat == "entropy":
        # Entropy-maximizing trigger: targets the entropy AL agent used by
        # paper #12126. Aligns trigger optimization with the actual AL
        # acquisition criterion in those experiments.
        sel_loss_fn = EntropySelectabilityLoss(victim, **sel_kwargs)
    else:
        raise ValueError(f"unknown threat: {cfg.threat!r}")

    # Optional perceptual loss: LPIPS (feature-space distance) or DISTS
    # (structure+texture similarity, Ding et al. 2020). Both consume images in
    # [-1, 1] (LPIPS) or [0, 1] (DISTS), so we keep two adapters below.
    perc_loss_fn = None
    perc_metric = None    # "lpips" | "dists" | None
    perc_to_input = None  # function: CIFAR-normalized → metric-expected range
    perc_weight = 0.0
    perc_budget = 0.0
    if cfg.perceptual_loss is not None:
        pcfg = cfg.perceptual_loss
        perc_metric = pcfg.get("metric")
        perc_budget = float(pcfg.get("budget", 0.05))
        perc_weight = float(pcfg.get("weight", 100.0))
        m = torch.tensor(pcfg["dataset_mean"], device=device).view(1, -1, 1, 1)
        s = torch.tensor(pcfg["dataset_std"], device=device).view(1, -1, 1, 1)
        if perc_metric == "lpips":
            import lpips
            perc_net = lpips.LPIPS(net=pcfg.get("net", "alex")).to(device)
            perc_net.eval()
            for p in perc_net.parameters():
                p.requires_grad_(False)
            perc_loss_fn = perc_net
            def perc_to_input(x_norm, m=m, s=s):
                # CIFAR-normalized → [0, 1] → [-1, 1]
                return (x_norm * s + m) * 2.0 - 1.0
            print(f"[dc.train] perceptual loss enabled: lpips net={pcfg.get('net','alex')} "
                  f"budget={perc_budget} weight={perc_weight}")
        elif perc_metric == "dists":
            from alalib.backdoor_attack.double_cross.dists import DISTS
            perc_net = DISTS().to(device)
            perc_net.eval()
            for p in perc_net.parameters():
                p.requires_grad_(False)
            perc_loss_fn = perc_net
            def perc_to_input(x_norm, m=m, s=s):
                # CIFAR-normalized → [0, 1]
                return (x_norm * s + m).clamp(0, 1)
            print(f"[dc.train] perceptual loss enabled: dists "
                  f"budget={perc_budget} weight={perc_weight}")
        else:
            raise ValueError(f"unknown perceptual metric: {perc_metric!r}")
    if cfg.tv_weight > 0.0:
        print(f"[dc.train] TV penalty enabled: weight={cfg.tv_weight} kind={cfg.tv_kind}")

    history: dict[str, list[float]] = {"mag": [], "sel": [], "total": [], "norm": [], "perc": [], "perc_dist": []}
    step = 0
    for epoch in range(cfg.epochs):
        progress = tqdm(dataloader, desc=f"DC train e{epoch}", leave=False)
        epoch_norms: list[float] = []
        epoch_in_budget = 0
        epoch_steps = 0
        for batch in progress:
            x = batch[0] if isinstance(batch, (list, tuple)) else batch
            x = x.to(device)
            B = x.shape[0]

            optimizer.zero_grad()
            if cfg.generator_type == "input_aware":
                # Per-image trigger: g(x_b) gives (B, C, H, W) directly.
                trigger_b = G(x)
                if cfg.trigger_constraint is not None:
                    trigger_b = apply_constraint(trigger_b, cfg.trigger_constraint)
                # MagLoss handles batched (B,...) input by averaging per-sample L2.
                l_mag = mag_loss_fn(trigger_b)
            else:
                # One trigger per minibatch — matches paper (sample-agnostic).
                noise = torch.randn(1, cfg.noise_dim, device=device)
                trigger = G(noise)            # (1, C, H, W) — raw generator output
                # Optional post-G constraint: MagLoss and SelLoss see the
                # post-constrained trigger, so G learns to allocate energy where
                # the constraint allows it.
                if cfg.trigger_constraint is not None:
                    trigger = apply_constraint(trigger, cfg.trigger_constraint)
                trigger_b = trigger.expand(B, -1, -1, -1)
                l_mag = mag_loss_fn(trigger.squeeze(0))
            # Always build the triggered image so the perceptual loss can run
            # regardless of the L2 budget gating (which still gates only the
            # selectability term, matching Algorithm 3).
            # Joint trigger + δ: when joint_pgd_steps > 0 AND trigger is in budget,
            # inner-loop optimize a per-sample δ before computing SelLoss. This
            # lets the trigger learn under the assumption that PGD will add δ
            # at poison-construction time. δ is detached, so only G receives the
            # outer gradient.
            def _clip(t):
                if cfg.clip_min is not None and cfg.clip_max is not None:
                    return torch.maximum(torch.minimum(t, cfg.clip_max), cfg.clip_min)
                return t

            if cfg.joint_pgd_steps > 0 and l_mag.detach().item() == 0.0:
                alpha_inner = cfg.joint_pgd_alpha if cfg.joint_pgd_alpha is not None else (cfg.joint_pgd_eps / 4)
                delta_inner = _inner_pgd_delta(
                    x, trigger_b.detach(), sel_loss_fn, _clip,
                    n_steps=cfg.joint_pgd_steps,
                    eps=cfg.joint_pgd_eps, alpha=alpha_inner,
                    train_scale=cfg.train_scale,
                )
            else:
                delta_inner = 0.0

            triggered_raw = x + cfg.train_scale * trigger_b + delta_inner
            triggered = _clip(triggered_raw)
            if l_mag.detach().item() == 0.0:
                l_sel = sel_loss_fn(triggered)
            else:
                # Magnitude out of budget → skip selectability for this step
                # (Algorithm 3, lines 9-11).
                l_sel = torch.zeros((), device=device)
            # Optional perceptual penalty on triggered vs clean (LPIPS / DISTS).
            if perc_loss_fn is not None:
                x_lp = perc_to_input(x)
                t_lp = perc_to_input(triggered)
                d = perc_loss_fn(x_lp, t_lp).flatten()
                # Soft hinge: zero below budget, quadratic above (same shape as MagLoss).
                l_perc = perc_weight * torch.relu(d - perc_budget).pow(2).mean()
            else:
                l_perc = torch.zeros((), device=device)
            # Optional TV penalty on the trigger pattern itself — directly
            # suppresses local oscillations regardless of CNN-feature distance.
            if cfg.tv_weight > 0.0:
                diff_h = trigger_b[:, :, 1:, :] - trigger_b[:, :, :-1, :]
                diff_w = trigger_b[:, :, :, 1:] - trigger_b[:, :, :, :-1]
                if cfg.tv_kind == "l2":
                    tv = diff_h.pow(2).mean() + diff_w.pow(2).mean()
                else:
                    tv = diff_h.abs().mean() + diff_w.abs().mean()
                l_tv = cfg.tv_weight * tv
            else:
                l_tv = torch.zeros((), device=device)
            # Track trigger L2 norm for diagnostics (independent of loss shape).
            # For input-aware mode we average per-sample L2 over the batch.
            trigger_norm = trigger_b.detach().view(B, -1).norm(p=2, dim=1).mean().item()

            loss = l_mag + l_sel + l_perc + l_tv
            loss.backward()
            optimizer.step()

            history["mag"].append(float(l_mag.detach().item()))
            history["sel"].append(float(l_sel.detach().item()))
            history["total"].append(float(loss.detach().item()))
            history["norm"].append(trigger_norm)
            if perc_loss_fn is not None:
                history["perc"].append(float(l_perc.detach().item()))
                history["perc_dist"].append(float(d.detach().mean().item()))
            if cfg.tv_weight > 0.0:
                history.setdefault("tv", []).append(float(l_tv.detach().item()))
            epoch_norms.append(trigger_norm)
            epoch_in_budget += int(l_mag.detach().item() == 0.0)
            epoch_steps += 1
            step += 1
            if step % log_every == 0:
                postfix = {"mag": history["mag"][-1], "sel": history["sel"][-1],
                           "norm": f"{trigger_norm:.2f}"}
                if perc_loss_fn is not None:
                    postfix[perc_metric] = f"{history['perc_dist'][-1]:.3f}"
                if cfg.tv_weight > 0.0:
                    postfix["tv"] = f"{history['tv'][-1]:.3f}"
                progress.set_postfix(**postfix)

        scheduler.step()
        # Per-epoch diagnostic line: shows norm distribution and how often sel
        # actually fired. If norm stays out of [cutoff-range, cutoff+range],
        # sel contributes 0 throughout that epoch.
        if epoch_norms:
            n_min = min(epoch_norms); n_max = max(epoch_norms)
            n_mean = sum(epoch_norms) / len(epoch_norms)
            in_pct = 100.0 * epoch_in_budget / max(epoch_steps, 1)
            print(f"[dc.train] e{epoch}: norm min={n_min:.2f} max={n_max:.2f} "
                  f"mean={n_mean:.2f} in_budget={in_pct:.1f}%")

    if out_path is not None:
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "state_dict": G.state_dict(),
                "config": asdict(cfg),
                "img_shape": list(img_shape),
            },
            out_path,
        )
        print(f"[double_cross.train] generator saved to {out_path}")
    return G, history
