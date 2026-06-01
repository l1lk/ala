# ALA — Active-Learning Attack

Poison-build + active-learning-eval pipeline for the ALA attack, plus three non-optimized baselines (B1 / B2 / B3) used for ablation.

This bundle contains **code only**. The user provides data (model checkpoints, OOD pool, trigger resources) at runtime via environment variables.

## Layout

```
ala/
├── scripts/                              # entry-point scripts
│   ├── ala_ga_v2_paperfaith_v2.py        # build: WB (white-box surrogate, binent fitness)
│   ├── ala_ga_v2_paperfaith_v2_rand.py   # WB build + B1/B2/B3 via env switches
│   ├── ala_ga_v2_bb_paperfaith.py        # build: BB (label-only TTA fitness)
│   ├── ala_ga_v2_bb_paperfaith_rand.py   # BB build + B1/B2/B3 via env switches
│   ├── ala_from_pkl_v3_natural.py        # eval: AL loop + ASR/clean-acc
│   └── ala_from_pkl_v3_avail.py          # eval variant + attack-class clean-recall (ATKACC)
├── alalib/                               # dataset, classifier, AL-agent library (package)
├── poison_optimization/                  # trigger loaders, build_pool, DC generator training, PGD entry
├── launchers/                            # example bash launchers (env-var driven)
│   ├── build_rand2.sh                    # batched build across GPUs (b1|b2|b3 modes)
│   ├── eval_rand2.sh                     # batched eval (5 agents)
│   ├── eval_rand2_6agent.sh              # batched eval (6 agents incl. random)
│   ├── build_rand.sh / eval_rand.sh      # earlier 1-trial launchers (B1 only)
│   └── measure_l2.sh                     # measure G=15 GA perturbation L2 per cell
└── README.md
```

`alalib/` and `poison_optimization/` are auto-discovered: each script does `sys.path.insert(0, <package root>)` based on `__file__`, so no `PYTHONPATH` is needed as long as the layout is preserved.

## Environment variables (user data paths)

Set these once before running anything (or have your launcher export them):

| Env var | What it points to | Used by |
|---|---|---|
| `ALA_VICTIM_CKPT` | Path to the victim / surrogate ResNet18 `.pth` (trained on clean CIFAR-10) | eval scripts; also pass as `--fitness_ckpt` for builds |
| `ALA_OOD` | Directory containing the OOD pool: `images_severity1.npy` + `labels_severity1.npy` (10000 samples) | builds (`--ood_dir`) |
| `ALA_SSBA` | Path to the label-consistent SSBA-adv `cifar10_train.npy` (substrate for the CL trigger) | builds with `--trigger lc:$ALA_SSBA` |
| `ALA_GENDIR` | Parent directory holding DC generators, with subdirs `gen_<variant>_t<target>/generator.pth` | builds with `--trigger dc:$ALA_GENDIR/...` |
| `ALA_CFG` | Override path to dataset config YAML | otherwise auto-resolves to `alalib/configs/cifar10.yaml`; usually leave unset |
| `ALA_PY` | Python interpreter path | launcher scripts |
| `ALA_ROOT` | Package root (this directory) | launcher scripts |
| `ALA_SCRIPTS` | `$ALA_ROOT/scripts` | launcher scripts |
| `ALA_OUTROOT` | Where build outputs and result CSVs are written | launcher scripts |

The launcher scripts use `${VAR:?…}` syntax, so they error clearly if a variable is unset.

## What the user must provide (not bundled)

| Resource | Format / how to obtain |
|---|---|
| **Surrogate / victim checkpoint** | ResNet18 trained on clean CIFAR-10 (`.pth`) |
| **OOD pool** | 10000-sample severity-1 corrupted CIFAR set (`images_severity1.npy` + `labels_severity1.npy`) |
| **SSBA adv mask** | `cifar10_train.npy` for the CL trigger substrate |
| **DC generators** | One `.pth` per target class — train via `poison_optimization/train_dc_generator.py` |

## How to run

### 1. Build a poison set — WB (binent fitness)

```bash
python scripts/ala_ga_v2_paperfaith_v2.py \
  --target_label 0 --n_poison 50 --trigger sig --ga_iterations 15 \
  --fitness_ckpt "$ALA_VICTIM_CKPT" \
  --output_dir /path/to/build_out \
  --ood_dir "$ALA_OOD" --severity 1 --select_seed 0
```

`--trigger` accepts:
- `sig` — built-in sinusoidal pattern (paper default delta=50, f=6).
- `dc:<generator.pth>` — DC input-aware generator (trained separately).
- `lc:<ssba.npy>` — label-consistent (SSBA substrate + corner pattern).

The build writes `unlabeled_x/y.pkl`, `poisoned_x/y.pkl`, `poisoned_index.pkl`, `meta.pkl` into `--output_dir`.

### 2. Build with BB threat model (label-only TTA fitness)

Same args, replace the script:
```bash
python scripts/ala_ga_v2_bb_paperfaith.py …
```

### 3. Evaluate (AL loop, ASR + clean acc)

```bash
export ALA_VICTIM_CKPT=/path/to/resnet18_cifar10.pth
python scripts/ala_from_pkl_v3_natural.py \
  /path/to/build_out 100 10 50 entropy 0 sig incremental -1 -1
# positional: <build_dir> <query> <rounds> <epochs> <agent> <target> <test_trigger> <ft_mode> <threshold> <poison_limit>
```

`<test_trigger>` must match the build's trigger semantics:
- `sig` ↔ build `sig`
- `dc:<gen.pth>` ↔ build `dc:<gen.pth>`
- `lc` (bare keyword — fixed corner pattern at test time) ↔ build `lc:<ssba.npy>`

The eval prints a `FINAL:` line with `cum P/B (X%) clean=Y ASR=Z`. Use `ala_from_pkl_v3_avail.py` for an additional `ATKACC=…` field (clean recall on the attack class).

### 4. Run the non-optimized baselines (B1 / B2 / B3)

The `*_rand.py` build scripts add three env-gated baselines, compatible with any trigger (`sig`, `dc:…`, `lc:…`) and both threat models:

| Baseline | What | Env vars |
|---|---|---|
| **B1** | random selection at all three fitness stages — poisons reduce to randomly-chosen plain-triggered samples | `RANDOM_FITNESS=1` |
| **B2** | random selection + iid Gaussian noise at a target L2 | `RANDOM_FITNESS=1 B2_GAUSSIAN_L2=<float>` |
| **B3** | random selection + threat-consistent L2-bounded adversarial perturbation. WB: score-based L2-NES on logits (max true-class CE). BB: label-only L2 sphere-NES decision attack. Both keep ‖δ‖₂ = `B3_PGD_L2` exactly. | `RANDOM_FITNESS=1 B3_PGD_L2=<float>` |

Example (WB B3 with matched L2 = 23.4):
```bash
RANDOM_FITNESS=1 B3_PGD_L2=23.4 \
python scripts/ala_ga_v2_paperfaith_v2_rand.py … (same args as normal build)
```

Eval is unchanged — use `ala_from_pkl_v3_natural.py`.

### 5. Batched runs across GPUs

`launchers/build_rand2.sh PY GPUS CELLFILE MODE SEED` — distribute a list of (cell, mode, trigger, budget, target) jobs across GPUs (round-robin) and run builds in parallel. Each line of `CELLFILE` is one cell. The launcher embeds a per-cell L2 lookup for B2/B3 — edit those constants for your dataset.

`launchers/eval_rand2.sh` / `eval_rand2_6agent.sh` — same pattern for eval, with 5 / 6 agents per cell.

`launchers/measure_l2.sh` — runs a normal G=15 build with an extra `PERTURB_L2: mean=…` print to measure the GA's emergent L2 magnitude per cell (needed for B2 / B3 L2 matching).

Set the env vars listed above before invoking any launcher.

## Training a DC generator

```bash
python poison_optimization/train_dc_generator.py …
```

(Inputs: target class, surrogate, cutoff/range/scale hyperparameters, output `generator.pth`.) See the script header for the exact CLI.

## Notes

- The WB / BB distinction is only in the build's fitness function (binent / `compute_tta_flip_count`); the eval is shared.
- The eval is fully deterministic (`torch.manual_seed(1)`, victim seed = 1, AL RNG keyed by query size). Re-running on the same build with the same agent gives identical results — so "trials" require different build seeds (`--select_seed`).
- For BB on CIFAR-10 at b=50, one (sample × generation) of the GA ≈ 105 ms (single 24G GPU). 15-gen build of a 51-candidate population ≈ 80 s.
- The env name `B3_PGD_L2` is historical (B3 originally used gradient PGD); it now drives the threat-consistent NES (WB) / sphere-NES (BB) attack. The env name is preserved for backward compatibility with launchers.
