"""Gradient-based per-sample image optimization for clean-label backdoor poisons.

Replaces ALA's random-mutation GA (which empirically gives ~0 entropy gain
beyond cherry-picking — see `evolve_images` analysis) with gradient ascent on
the AL fitness function.

The two backdoor scenario constraints (set by the user):

  (C1) **Same trigger for all poisons** — required so the same trigger
       activates the backdoor at test time. We freeze a single trigger
       (SIG, or a pretrained DC generator's output) and optimize only the
       underlying image.

  (C2) **Clean-label, target-class only** — the human annotator labels the
       sample by its visual class, so the underlying image must look like
       the target class. We bound the per-pixel image perturbation by an
       L∞ budget so the visual semantics stay intact.

What we optimize:
  For each target-class OOD candidate x_clean, find a small image
  perturbation δ (||δ||_∞ ≤ eps) such that
      poison = clip( x_clean + δ + trigger )
  maximizes the AL fitness — entropy by default. The poison's underlying
  image is x_clean + δ (visually nearly identical to x_clean), and the
  *visible* trigger is the same global trigger as in all other poisons.

Trigger sources supported:
  --trigger sig                Procedural SIG pattern (paper #12126 default)
  --trigger dc:<path/to/.pth>  DC generator checkpoint (noise seed=0)

Fitness functions:
  --fitness entropy            -Σ p log p (matches entropy AL agent)
  --fitness neg_margin         (top2 - top1), maximize → margin agent fits

Outputs (pkl files, same layout as paper's optimize_uncertainty_cifar10.py):
  poisoned_x.pkl   tensor (N_POISON, 3, 32, 32) of optimized poisons
  poisoned_y.pkl   tensor (N_POISON, 10) one-hot, all target class
  poisoned_index.pkl  indices in the unlabeled pool where poisons sit
  unlabeled_x.pkl  tensor (POOL_SIZE, 3, 32, 32) including poisons
  unlabeled_y.pkl  tensor (POOL_SIZE, 10) one-hot pool labels

Use the same downstream AL pipeline (ala_from_pkl_v2.py) to evaluate.
"""
from __future__ import annotations

# Workspace path config (refactored from hardcoded server paths).
from paths import OOD_DATASET_DIR, TRAINED_MODELS_DIR

import argparse
import os
import pickle
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml

# Local imports — work under `python -m poison_optimization.pgd_image_optimize`.
from alalib.backdoor_attack.double_cross.generator import DoubleCrossGenerator
from alalib.core_base.helper_functions import get_dataset_by_name


# --- Normalization (CIFAR-10) -----------------------------------------------
# Matches `alalib/datasets/cifar10.py` and the canonical
# `alalib/backdoor_attack/utils/aggregate_block/bd_attack_generate.clip_image`.
CIFAR_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR_STD = (0.2023, 0.1994, 0.2010)


def make_clip(device: torch.device):
    mean = torch.tensor(CIFAR_MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(CIFAR_STD, device=device).view(1, 3, 1, 1)
    cmin = (0.0 - mean) / std
    cmax = (1.0 - mean) / std

    def clip(x: torch.Tensor) -> torch.Tensor:
        return torch.maximum(torch.minimum(x, cmax), cmin)

    return clip, cmin, cmax


# --- Trigger loaders --------------------------------------------------------
def load_trigger_sig(delta: float, f: float, device: torch.device) -> torch.Tensor:
    """Paper-faithful SIG pattern in normalized space.

    Sinusoid varies along HEIGHT (horizontal stripes) — matches
    `alalib.backdoor_attack.utils.bd_img_transform.sig.sigTriggerAttack`.
    """
    H, W, C = 32, 32, 3
    pat = np.zeros((C, H, W), dtype=np.float32)
    for j in range(H):
        pat[:, j, :] = delta * np.sin(2 * np.pi * j * f / H)
    pat_t = torch.from_numpy(pat).to(device).unsqueeze(0)
    std = torch.tensor(CIFAR_STD, device=device).view(1, 3, 1, 1)
    return pat_t / 255.0 / std


def load_trigger_dc(ckpt_path: str, device: torch.device, scale_field: str = "train_scale",
                    noise_seed: int = 0) -> torch.Tensor:
    """Sample one fixed trigger from a saved DC generator.

    Uses `scale_field` ('train_scale' or 'test_scale') from the saved config.
    If the ckpt config has a 'trigger_constraint' dict (highpass / patch),
    that constraint is re-applied to ``G(noise)`` before scaling — matching
    the constraint that was applied during training.
    """
    from alalib.backdoor_attack.double_cross.trigger_constraints import apply_constraint
    ckpt = torch.load(ckpt_path, map_location=device)
    cfg = ckpt["config"]
    G = DoubleCrossGenerator(
        noise_dim=cfg["noise_dim"],
        img_shape=tuple(ckpt["img_shape"]),
        base_channels=cfg["base_channels"],
    ).to(device)
    G.load_state_dict(ckpt["state_dict"])
    G.eval()
    gen = torch.Generator(device="cpu").manual_seed(noise_seed)
    noise = torch.randn(1, cfg["noise_dim"], generator=gen).to(device)
    with torch.no_grad():
        raw = G(noise)
        constrained = apply_constraint(raw, cfg.get("trigger_constraint"))
        trig = constrained * float(cfg[scale_field])
    return trig


# --- Fitness functions ------------------------------------------------------
def fitness_entropy(logits: torch.Tensor) -> torch.Tensor:
    log_probs = F.log_softmax(logits, dim=1)
    probs = log_probs.exp()
    return -(probs * log_probs).sum(dim=1)


def fitness_neg_margin(logits: torch.Tensor) -> torch.Tensor:
    probs = F.softmax(logits, dim=1)
    top2 = probs.topk(2, dim=1).values
    return top2[:, 1] - top2[:, 0]  # negate margin so larger = more uncertain


FITNESS_FNS = {"entropy": fitness_entropy, "neg_margin": fitness_neg_margin}


# --- PGD-based per-sample optimization --------------------------------------
def pgd_optimize_poisons(
    x_clean: torch.Tensor,           # (N, C, H, W) target-class candidates in normalized space
    trigger: torch.Tensor,           # (1, C, H, W) frozen trigger, normalized
    victim: torch.nn.Module,
    fitness_fn,
    steps: int = 30,
    eps: float = 0.05,
    alpha: float | None = None,
    batch_size: int = 64,
    clip=None,
) -> torch.Tensor:
    """Maximize fitness( victim( clip(x_clean + δ + trigger) ) ) over δ.

    L∞ bound on δ ensures the underlying image stays visually close to
    x_clean (clean-label constraint). Step size α defaults to eps/4.

    Returns the optimized poisons (with trigger applied), shape (N, C, H, W).
    """
    if alpha is None:
        alpha = eps / 4
    victim.eval()
    for p in victim.parameters():
        p.requires_grad_(False)

    optimized = []
    for start in range(0, x_clean.shape[0], batch_size):
        end = min(start + batch_size, x_clean.shape[0])
        x = x_clean[start:end]
        delta = torch.zeros_like(x, requires_grad=True)

        for step in range(steps):
            x_pert = clip(x + delta) if clip is not None else (x + delta)
            x_poison = clip(x_pert + trigger) if clip is not None else (x_pert + trigger)
            logits = victim(x_poison)
            fit = fitness_fn(logits).mean()
            grad = torch.autograd.grad(fit, delta, retain_graph=False)[0]
            with torch.no_grad():
                # Gradient ASCENT on fitness (maximize entropy / minimize margin).
                delta = delta + alpha * grad.sign()
                # Project to L∞ ball.
                delta = torch.clamp(delta, -eps, eps)
            delta.requires_grad_(True)

        with torch.no_grad():
            x_pert = clip(x + delta) if clip is not None else (x + delta)
            final = clip(x_pert + trigger) if clip is not None else (x_pert + trigger)
        optimized.append(final.detach())
    return torch.cat(optimized, dim=0)


# --- Pool assembly (matches paper's optimize_uncertainty_cifar10 layout) ----
def build_pool(x_ood: torch.Tensor, y_ood_one_hot: torch.Tensor,
               poisons: torch.Tensor, poison_orig_indices: np.ndarray,
               poison_y: torch.Tensor, seed: int = 0):
    """Mirror the paper's `shuffled_data` / `surrogate_in_shuffled` layout.

    Replaces OOD samples at `poison_orig_indices` with the GA-optimized
    poisons, then shuffles the whole pool. Returns (shuffled_x,
    shuffled_y, poison_indices_in_shuffled).
    """
    N = x_ood.shape[0]
    all_x = x_ood.clone()
    all_y = y_ood_one_hot.clone()
    all_x[poison_orig_indices] = poisons
    all_y[poison_orig_indices] = poison_y

    rng = torch.Generator(device="cpu").manual_seed(seed)
    perm = torch.randperm(N, generator=rng)
    shuffled_x = all_x[perm]
    shuffled_y = all_y[perm]

    poison_set = set(int(i) for i in poison_orig_indices.tolist())
    poison_in_shuffled = [int(i) for i, p in enumerate(perm.tolist()) if p in poison_set]
    return shuffled_x, shuffled_y, torch.tensor(poison_in_shuffled, dtype=torch.long)


# --- CLI / main -------------------------------------------------------------
def parse_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", default="cifar10", choices=["cifar10"])
    p.add_argument("--data_folder", default="data")
    p.add_argument("--ood_npy", default=str(OOD_DATASET_DIR / "acc_0.9/images_severity1.npy"))
    p.add_argument("--ood_labels_npy", default=str(OOD_DATASET_DIR / "acc_0.9/labels_severity1.npy"))
    p.add_argument("--victim_ckpt",
                   default=str(TRAINED_MODELS_DIR / "resnet18_al_sgd/run_1/best.pth"))
    p.add_argument("--target_label", type=int, default=0)
    p.add_argument("--n_poison", type=int, default=100)
    # Trigger
    p.add_argument("--trigger", type=str, default="sig",
                   help="'sig' for procedural SIG, or 'dc:<path>' for a DC generator ckpt.")
    p.add_argument("--sig_delta", type=float, default=40.0)
    p.add_argument("--sig_f", type=float, default=6.0)
    # PGD hyperparams
    p.add_argument("--fitness", choices=["entropy", "neg_margin"], default="entropy")
    p.add_argument("--steps", type=int, default=30,
                   help="PGD iterations per sample.")
    p.add_argument("--eps", type=float, default=0.05,
                   help="L∞ budget on the image perturbation (normalized space; "
                        "0.05 ≈ 0.01 in pixel space — visually imperceptible).")
    p.add_argument("--alpha", type=float, default=None,
                   help="Per-step PGD size; defaults to eps/4.")
    p.add_argument("--batch_size", type=int, default=64)
    # Output
    p.add_argument("--output_dir", required=True)
    p.add_argument("--shuffle_seed", type=int, default=0)
    p.add_argument("--device", default="cuda")
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    device = torch.device(args.device)

    # --- Dataset / victim ---
    cfg_path = Path(__file__).resolve().parent.parent / "alalib" / "configs" / f"{args.dataset}.yaml"
    with cfg_path.open() as f:
        config = yaml.load(f, yaml.Loader)
    DatasetClass = get_dataset_by_name(args.dataset)
    DatasetClass.inject_config(config)
    torch.manual_seed(1)
    np.random.seed(1)
    ds = DatasetClass(args.data_folder, config, np.random.default_rng(1), encoded=False)

    victim = ds.get_classifier(torch.Generator(device="cpu").manual_seed(1)).to(device)
    state = torch.load(args.victim_ckpt, map_location=device)
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    victim.load_state_dict(state)
    victim.eval()

    clip, cmin, cmax = make_clip(device)

    # --- Trigger ---
    if args.trigger == "sig":
        trigger = load_trigger_sig(args.sig_delta, args.sig_f, device)
    elif args.trigger.startswith("dc:"):
        trigger = load_trigger_dc(args.trigger[3:], device, scale_field="train_scale")
    else:
        raise ValueError(f"unknown --trigger: {args.trigger}")
    print(f"[pgd_opt] trigger L2 norm: {trigger.flatten().norm(p=2).item():.3f}")

    # --- OOD pool / candidates ---
    x_ood = torch.from_numpy(np.load(args.ood_npy)).float().to(device)
    y_ood = torch.from_numpy(np.load(args.ood_labels_npy)).long()
    print(f"[pgd_opt] OOD pool: {x_ood.shape[0]} samples "
          f"(target class={(y_ood == args.target_label).sum().item()})")

    target_idx = (y_ood == args.target_label).nonzero(as_tuple=True)[0]
    assert len(target_idx) >= args.n_poison, (
        f"only {len(target_idx)} target-class OOD samples but n_poison={args.n_poison}"
    )

    # Pick the top-N_POISON by initial fitness on (clean + trigger) — same
    # initialization heuristic as `optimize_uncertainty_cifar10.py` (top-budget+1
    # by entropy). The PGD-optimized fitness will dominate the final ranking,
    # but starting from the best candidates avoids wasting PGD steps on samples
    # where the trigger fundamentally can't induce uncertainty.
    fitness_fn = FITNESS_FNS[args.fitness]
    with torch.no_grad():
        init_triggered = clip(x_ood[target_idx] + trigger.expand(len(target_idx), -1, -1, -1))
        init_fit = []
        for i in range(0, len(init_triggered), 256):
            init_fit.append(fitness_fn(victim(init_triggered[i:i+256])).cpu())
        init_fit = torch.cat(init_fit)
    top_in_target = init_fit.topk(args.n_poison).indices
    candidate_ood_idx = target_idx[top_in_target].cpu().numpy()
    x_candidates = x_ood[target_idx[top_in_target]]
    print(f"[pgd_opt] initial fitness on top-{args.n_poison} candidates: "
          f"mean={init_fit[top_in_target].mean().item():.3f}  "
          f"max={init_fit[top_in_target].max().item():.3f}")

    # --- PGD optimization ---
    print(f"[pgd_opt] PGD: steps={args.steps} eps={args.eps} alpha={args.alpha or args.eps/4} "
          f"fitness={args.fitness}")
    poisons = pgd_optimize_poisons(
        x_candidates, trigger, victim, fitness_fn,
        steps=args.steps, eps=args.eps, alpha=args.alpha,
        batch_size=args.batch_size, clip=clip,
    )
    # Final fitness diagnostic
    with torch.no_grad():
        post_fit = []
        for i in range(0, len(poisons), 256):
            post_fit.append(fitness_fn(victim(poisons[i:i+256])).cpu())
        post_fit = torch.cat(post_fit)
    print(f"[pgd_opt] post-PGD fitness on {args.n_poison} poisons: "
          f"mean={post_fit.mean().item():.3f}  "
          f"min={post_fit.min().item():.3f}  max={post_fit.max().item():.3f}")

    # --- Assemble pool (paper-faithful layout) ---
    y_ood_one_hot = F.one_hot(y_ood, num_classes=10).float().to(device)
    poison_y_one_hot = torch.zeros(args.n_poison, 10, device=device)
    poison_y_one_hot[:, args.target_label] = 1.0

    shuffled_x, shuffled_y, poison_idx_shuffled = build_pool(
        x_ood, y_ood_one_hot, poisons, candidate_ood_idx, poison_y_one_hot,
        seed=args.shuffle_seed,
    )

    # --- Save ---
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "poisoned_x.pkl").open("wb") as f:
        pickle.dump(poisons.cpu(), f)
    with (out_dir / "poisoned_y.pkl").open("wb") as f:
        pickle.dump(poison_y_one_hot.cpu(), f)
    with (out_dir / "poisoned_index.pkl").open("wb") as f:
        pickle.dump(poison_idx_shuffled, f)
    with (out_dir / "unlabeled_x.pkl").open("wb") as f:
        pickle.dump(shuffled_x.cpu(), f)
    with (out_dir / "unlabeled_y.pkl").open("wb") as f:
        pickle.dump(shuffled_y.cpu(), f)
    # Save a small meta file for traceability
    meta = {
        "trigger": args.trigger,
        "fitness": args.fitness,
        "steps": args.steps,
        "eps": args.eps,
        "alpha": args.alpha,
        "n_poison": args.n_poison,
        "target_label": args.target_label,
        "init_fitness_mean": float(init_fit[top_in_target].mean()),
        "post_fitness_mean": float(post_fit.mean()),
    }
    with (out_dir / "meta.pkl").open("wb") as f:
        pickle.dump(meta, f)
    print(f"[pgd_opt] saved to {out_dir}")
    print(f"[pgd_opt] fitness gain: {meta['init_fitness_mean']:.3f} → "
          f"{meta['post_fitness_mean']:.3f}")


if __name__ == "__main__":
    main(sys.argv[1:])
