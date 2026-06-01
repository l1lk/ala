"""Train a Double-Cross generator (Vicarte et al., USENIX Sec'21) offline.

Group A baseline. Loads a pretrained victim classifier, freezes it, and trains
a sample-agnostic trigger generator against it. The result is a checkpoint
that the AL training scripts (al_training/attack_al_*) consume via
``--attack double_cross --patch_mask_path /path/to/generator.pth``.

Generic across the three datasets used in ALA — switch via ``--dataset``. The
trainer reuses the same dataset / classifier loading machinery as the AL
pipeline so victim arch + preprocessing match exactly.

Example:
    python -m poison_optimization.train_dc_generator \\
        --dataset cifar10 \\
        --checkpoint $ALATTACK_ROOT/trained_models/resnet18_al_sgd/run_1/best.pth \\
        --target_label 0 --threat gray_box \\
        --cutoff 4 --range 2 --train_scale 0.75 --test_scale 1.125 \\
        --epochs 50 --batch_size 64 --lr 2e-3 \\
        --output_dir $ALATTACK_ROOT/saved_double_cross_generators/cifar10_t0_gray
"""
from __future__ import annotations

# Workspace path config (refactored from hardcoded server paths).
from paths import DC_GENERATORS_DIR, WORKSPACE_ROOT

import argparse
import os
import sys
from pathlib import Path

import torch
import yaml
from torch.utils.data import DataLoader

from alalib.backdoor_attack.double_cross.train import DCTrainConfig, train_dc_generator
from alalib.core_base.helper_functions import get_dataset_by_name


# Dataset-name → (config-yaml-name, image-shape) sanity defaults. Image shape
# is inferred from the dataset/config but we keep a fallback for fail-fast.
DATASET_DEFAULT_IMG_SHAPE = {
    "cifar10": (3, 32, 32),
    "svhn": (3, 32, 32),
    "fashionmnist": (1, 28, 28),
    "fashion_mnist": (1, 28, 28),
}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", required=True, choices=list(DATASET_DEFAULT_IMG_SHAPE.keys()))
    p.add_argument("--data_folder", default="data")
    p.add_argument("--config_path", default=None,
                   help="YAML config; defaults to alalib/configs/<dataset>.yaml")
    p.add_argument("--checkpoint", required=True,
                   help="Path to a pretrained victim .pth checkpoint")
    # Threat
    p.add_argument("--threat", choices=["gray_box", "black_box", "entropy"], default="gray_box",
                   help="Selectability loss: gray_box=margin (DC default), "
                        "black_box=target-prob (DC paper), entropy=Shannon entropy "
                        "(matches paper #12126 entropy AL agent).")
    p.add_argument("--target_label", type=int, default=0)
    # Stealth budget (paper Algorithm 2)
    p.add_argument("--cutoff", type=float, default=4.0)
    p.add_argument("--range", type=float, default=2.0)
    # Train/test scales (paper Section 5.1)
    p.add_argument("--train_scale", type=float, default=0.75)
    p.add_argument("--test_scale", type=float, default=1.125)
    # Optimization
    p.add_argument("--noise_dim", type=int, default=100)
    p.add_argument("--base_channels", type=int, default=64)
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--lr", type=float, default=2e-3)
    p.add_argument("--lr_decay_step", type=int, default=200)
    p.add_argument("--lr_decay_gamma", type=float, default=0.1)
    p.add_argument("--selectability_weight", type=float, default=None,
                   help="Override selectability loss weight (defaults: 100 gray-box, 10 black-box)")
    # IO
    p.add_argument("--output_dir", default=None,
                   help="Where to save the trained generator. Defaults to "
                        "$ALATTACK_ROOT/saved_double_cross_generators/<dataset>_t<target>_<threat>/")
    p.add_argument("--output_name", default="generator.pth")
    # Misc
    p.add_argument("--device", default="cuda")
    p.add_argument("--num_workers", type=int, default=2)
    p.add_argument("--pool_seed", type=int, default=1)
    p.add_argument("--model_seed", type=int, default=1)
    # Stealth-aware constraints applied AFTER the generator's raw output.
    # MagLoss / SelLoss see the post-constraint trigger, so the generator
    # learns to concentrate energy where the constraint permits.
    p.add_argument("--trigger_constraint",
                   choices=["none", "highpass", "patch"], default="none",
                   help="Post-generator trigger constraint kind.")
    p.add_argument("--trigger_freq_cutoff", type=float, default=8.0,
                   help="For trigger_constraint=highpass: radius of zeroed FFT center in shifted coords.")
    p.add_argument("--trigger_patch_size", type=int, default=4,
                   help="For trigger_constraint=patch: side length of the kept square region.")
    p.add_argument("--trigger_patch_position",
                   choices=["bottom_right", "bottom_left", "top_right", "top_left", "center"],
                   default="bottom_right",
                   help="For trigger_constraint=patch: which corner/center keeps the trigger.")
    # LPIPS-based perceptual budget — soft penalty applied to (clean, triggered)
    # image pair. Lets trigger have large pixel-L2 as long as the perceptual
    # distance stays under budget. relu(LPIPS - budget)^2.
    p.add_argument("--perceptual_metric", choices=["none", "lpips", "dists"], default="none",
                   help="Perceptual budget metric. 'lpips' uses Zhang et al.'s LPIPS distance; "
                        "'dists' uses Ding et al.'s structure+texture similarity (VGG16 features).")
    p.add_argument("--perceptual_net", choices=["alex", "vgg", "squeeze"], default="alex",
                   help="LPIPS backbone (only used when --perceptual_metric=lpips).")
    p.add_argument("--perceptual_budget", type=float, default=0.05,
                   help="Perceptual distance threshold: penalty kicks in when LPIPS > budget.")
    p.add_argument("--perceptual_weight", type=float, default=100.0,
                   help="Multiplier on the hinged perceptual loss term.")
    # Joint trigger + δ optimization: inner-loop PGD on a per-sample δ during
    # each outer step, so the trigger learns to leave room for δ. δ is detached
    # before the outer SelLoss backward; only the generator receives the gradient.
    p.add_argument("--joint_pgd_steps", type=int, default=0,
                   help="Inner PGD steps on δ during trigger training (0 = standard DC). "
                        "Typical: 5-15.")
    p.add_argument("--joint_pgd_eps", type=float, default=0.05,
                   help="L∞ budget for inner δ. Matches inference-time PGD ε.")
    p.add_argument("--joint_pgd_alpha", type=float, default=None,
                   help="Inner PGD step size. None → eps / 4.")
    p.add_argument("--generator_type", choices=["noise", "input_aware"], default="noise",
                   help="'noise': paper-faithful DCGAN-style noise→trigger (one trigger per attack). "
                        "'input_aware': U-Net trigger conditioned on the clean image (per-poison trigger).")
    # Total-Variation penalty on the trigger pattern (suppresses local oscillations).
    p.add_argument("--tv_weight", type=float, default=0.0,
                   help="Weight on TV(trigger). 0 disables. Direct attack on weavy artifacts.")
    p.add_argument("--tv_kind", choices=["l1", "l2"], default="l1",
                   help="'l1' = mean|∇trigger|, 'l2' = mean(∇trigger)^2.")
    return p.parse_args(argv)


def _load_config(args: argparse.Namespace) -> dict:
    cfg_path = Path(args.config_path) if args.config_path else (
        WORKSPACE_ROOT / "alalib" / "configs" / f"{args.dataset.lower().replace('_','')}.yaml"
    )
    # Fallback: try with underscore spelling too (svhn / fashion_mnist / fashionmnist).
    if not cfg_path.exists():
        alt = WORKSPACE_ROOT / "alalib" / "configs" / f"{args.dataset.lower()}.yaml"
        if alt.exists():
            cfg_path = alt
    if not cfg_path.exists():
        raise FileNotFoundError(
            f"Could not find dataset config YAML. Tried {cfg_path}. "
            f"Pass --config_path explicitly."
        )
    with cfg_path.open() as f:
        return yaml.load(f, yaml.Loader)


_NORM_PARAMS = {
    # (mean, std) per channel — matches alalib datasets' torchvision Normalize.
    "cifar10":      ((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
    "svhn":         ((0.4377, 0.4438, 0.4728), (0.1980, 0.2010, 0.1970)),
    "fashionmnist": ((0.2860,),                (0.3530,)),
    "fashion_mnist":((0.2860,),                (0.3530,)),
}


def _resolve_clip_bounds(dataset_name: str, device: str) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """Return (clip_min, clip_max) per channel in normalized space, or (None, None)."""
    params = _NORM_PARAMS.get(dataset_name.lower())
    if params is None:
        return None, None
    mean, std = params
    C = len(mean)
    m = torch.tensor(mean, device=device).view(1, C, 1, 1)
    s = torch.tensor(std, device=device).view(1, C, 1, 1)
    return (0.0 - m) / s, (1.0 - m) / s


def _build_victim(args: argparse.Namespace, dataset) -> torch.nn.Module:
    """Instantiate the dataset's classifier and load the checkpoint into it."""
    model_rng = torch.Generator(device="cpu").manual_seed(args.model_seed)
    classifier = dataset.get_classifier(model_rng)
    classifier = classifier.to(args.device)

    state = torch.load(args.checkpoint, map_location=args.device)
    # Handle both raw state_dict and dict-with-state_dict formats.
    if isinstance(state, dict) and "state_dict" in state and not all(
        k.startswith(("layer", "conv", "fc", "bn", "downsample", "features", "classifier"))
        for k in state.keys()
    ):
        state = state["state_dict"]
    classifier.load_state_dict(state)
    classifier.eval()
    return classifier


def _build_train_dataloader(args: argparse.Namespace, dataset) -> DataLoader:
    """Wrap dataset.x_train / y_train into a DataLoader for generator training."""
    x = dataset.x_train
    if not torch.is_tensor(x):
        x = torch.as_tensor(x)
    # Some datasets store NHWC; we want NCHW. Detect by channel count heuristic.
    if x.dim() == 4 and x.shape[-1] in (1, 3) and x.shape[1] not in (1, 3):
        x = x.permute(0, 3, 1, 2).contiguous()
    x = x.float()
    # Normalize to [0,1] if values look like uint8 [0..255].
    if x.max() > 5.0:
        x = x / 255.0
    ds = torch.utils.data.TensorDataset(x)
    return DataLoader(ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers,
                      drop_last=True)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    config = _load_config(args)

    DatasetClass = get_dataset_by_name(args.dataset)
    DatasetClass.inject_config(config)
    # Match the existing AL entry-script convention: numpy generator for the
    # data pool, torch generator for model init. The dataset class internally
    # calls pool_rng.shuffle(...) which is numpy-only API.
    import numpy as np
    pool_rng = np.random.default_rng(args.pool_seed)
    torch.manual_seed(args.model_seed)
    np.random.seed(args.model_seed)
    dataset = DatasetClass(args.data_folder, config, pool_rng, encoded=False)

    img_shape = DATASET_DEFAULT_IMG_SHAPE[args.dataset.lower()]
    victim = _build_victim(args, dataset)
    dataloader = _build_train_dataloader(args, dataset)

    # Save layout: <output_dir>/<output_name>
    if args.output_dir is None:
        out_dir = DC_GENERATORS_DIR / f"{args.dataset.lower()}_t{args.target_label}_{args.threat}"
    else:
        out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / args.output_name

    # Per-channel clip bounds in normalized space. Derived from the dataset's
    # Normalize mean/std so the triggered image stays inside the valid
    # normalized range — matches the canonical clip in
    # alalib/backdoor_attack/.../bd_attack_generate.clip_image.
    clip_min, clip_max = _resolve_clip_bounds(args.dataset, args.device)

    # Build optional trigger constraint dict from CLI flags.
    if args.trigger_constraint == "highpass":
        trig_constraint = {"kind": "highpass", "cutoff_freq": float(args.trigger_freq_cutoff)}
    elif args.trigger_constraint == "patch":
        trig_constraint = {"kind": "patch",
                           "patch_size": int(args.trigger_patch_size),
                           "position": args.trigger_patch_position}
    else:
        trig_constraint = None

    # Build optional perceptual loss config.
    perc_loss_cfg = None
    if args.perceptual_metric in ("lpips", "dists"):
        norm_params = _NORM_PARAMS.get(args.dataset.lower())
        if norm_params is None:
            raise SystemExit(f"perceptual loss needs dataset mean/std; missing for {args.dataset}")
        mean, std = norm_params
        perc_loss_cfg = {
            "metric": args.perceptual_metric,
            "budget": float(args.perceptual_budget),
            "weight": float(args.perceptual_weight),
            "dataset_mean": list(mean),
            "dataset_std": list(std),
        }
        if args.perceptual_metric == "lpips":
            perc_loss_cfg["net"] = args.perceptual_net

    cfg = DCTrainConfig(
        threat=args.threat,
        target_label=args.target_label,
        cutoff=args.cutoff,
        range=args.range,
        train_scale=args.train_scale,
        test_scale=args.test_scale,
        noise_dim=args.noise_dim,
        base_channels=args.base_channels,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        lr_decay_step=args.lr_decay_step,
        lr_decay_gamma=args.lr_decay_gamma,
        selectability_weight=args.selectability_weight,
        clip_min=clip_min,
        clip_max=clip_max,
        trigger_constraint=trig_constraint,
        perceptual_loss=perc_loss_cfg,
        joint_pgd_steps=int(args.joint_pgd_steps),
        joint_pgd_eps=float(args.joint_pgd_eps),
        joint_pgd_alpha=args.joint_pgd_alpha,
        generator_type=args.generator_type,
        tv_weight=float(args.tv_weight),
        tv_kind=args.tv_kind,
    )

    print(f"[train_dc_generator] dataset={args.dataset} threat={args.threat} "
          f"target={args.target_label} cutoff={args.cutoff} range={args.range}")
    print(f"[train_dc_generator] victim ckpt: {args.checkpoint}")
    print(f"[train_dc_generator] saving to:   {out_path}")

    train_dc_generator(
        victim=victim,
        dataloader=dataloader,
        img_shape=img_shape,
        cfg=cfg,
        device=args.device,
        out_path=out_path,
    )
    print(f"[train_dc_generator] done. Generator at {out_path}")


if __name__ == "__main__":
    main(sys.argv[1:])
