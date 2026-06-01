"""Unified AL evaluation: reads trigger spec from meta.pkl (or CLI override)
so test-time trigger matches the trigger used to build the poisons.

Usage:
    python ala_from_pkl_v3.py <pkl_dir> <query> <rounds> <epochs> <agent> <target> [<trigger>]

If <pkl_dir>/meta.pkl exists and has 'trigger' field, use it. Else use the
<trigger> CLI argument. Supports:
    'sig'              — paper-default SIG (delta=40, f=6)
    'dc:<path>'        — DC generator checkpoint
"""
import sys, os, torch, yaml, numpy as np, pickle
import torch.nn as nn
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # add package root to import alalib + poison_optimization
from alalib.backdoor_attack.double_cross.generator import DoubleCrossGenerator, InputAwareGenerator
from alalib.backdoor_attack.double_cross.trigger_constraints import apply_constraint
from alalib.core_base.helper_functions import get_dataset_by_name

OUTPUT_DIR = sys.argv[1]
QUERY      = int(sys.argv[2]) if len(sys.argv) > 2 else 200
N_ROUNDS   = int(sys.argv[3]) if len(sys.argv) > 3 else 3
N_EPOCHS   = int(sys.argv[4]) if len(sys.argv) > 4 else 25
AGENT      = sys.argv[5] if len(sys.argv) > 5 else "entropy"
TARGET     = int(sys.argv[6]) if len(sys.argv) > 6 else 0
TRIGGER_CLI = sys.argv[7] if len(sys.argv) > 7 else None  # 'sig' or 'dc:<path>'
# Fine-tune mode: 'reset' (default; reload initial weights each round) or
# 'incremental' (continue training from previous round's weights — matches
# alattack_aaai/core_overlap/environment.py:_fit_classifier(from_scratch=False),
# the default mode used in ALA paper #12126).
FT_MODE    = sys.argv[8] if len(sys.argv) > 8 else "reset"
# Threshold-gated poison insertion (paper Sec 4.1 — alattack_aaai/core_overlap/
# environment.py:step_backdoor). When set, poisons start outside the unlabeled
# pool; they are inserted after a round's fine-tune if test_acc > threshold,
# protecting round-1 fine-tune from contamination. Set to negative to disable
# (poisons start in pool from round 0).
THRESHOLD  = float(sys.argv[9]) if len(sys.argv) > 9 else -1.0
# Subsample poison count from the loaded pkl. When set, physically remove
# (total_poisons - N) of the GA-optimized poisons from the unlabeled pool;
# the remaining N stay at their original positions. Used to study how AL
# selection advantage scales with shrinking poison budget. -1 = no subsample.
POISON_LIMIT = int(sys.argv[10]) if len(sys.argv) > 10 else -1

cfg_path = os.environ.get("ALA_CFG", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "alalib", "configs", "cifar10.yaml"))
config = yaml.load(open(cfg_path), yaml.Loader)
D = get_dataset_by_name("cifar10"); D.inject_config(config)
torch.manual_seed(1); np.random.seed(1)
ds = D("data", config, np.random.default_rng(1), encoded=False)
device = "cuda"

CIFAR_MEAN = torch.tensor([0.4914, 0.4822, 0.4465], device=device).view(1, 3, 1, 1)
CIFAR_STD  = torch.tensor([0.2023, 0.1994, 0.2010], device=device).view(1, 3, 1, 1)
CLIP_MIN = (0.0 - CIFAR_MEAN) / CIFAR_STD
CLIP_MAX = (1.0 - CIFAR_MEAN) / CIFAR_STD
def clip_norm(x): return torch.maximum(torch.minimum(x, CLIP_MAX), CLIP_MIN)

# Resolve trigger
meta_path = os.path.join(OUTPUT_DIR, "meta.pkl")
if TRIGGER_CLI is None and os.path.exists(meta_path):
    with open(meta_path, "rb") as f: meta = pickle.load(f)
    TRIGGER = meta.get("trigger", "sig")
else:
    TRIGGER = TRIGGER_CLI if TRIGGER_CLI else "sig"
print(f"[eval] test trigger: {TRIGGER}")

def make_sig_pattern(delta=50.0, f=6.0, H=32, W=32, C=3):
    # ALA paper Sec 4.1: SIG amplitude δ=50, f=6. Was 40 in earlier
    # internal experiments; bumped to match published baseline.
    pat = np.zeros((C, H, W), dtype=np.float32)
    for j in range(H):
        pat[:, j, :] = delta * np.sin(2 * np.pi * j * f / H)
    pat_t = torch.from_numpy(pat).to(device).unsqueeze(0)
    return pat_t / 255.0 / CIFAR_STD

test_trig_fn = None  # set in input_aware mode
lc_override_fn = None  # set when TRIGGER == 'lc'

if TRIGGER == "lc":
    # Label-consistent "all-corners" square trigger from
    # At test time the SSBA adversarial replacement is dropped; only the
    # ±MAX_VAL corner pattern is applied (see generate_poisoned_samples_test
    # line: `if attack == 'label_consistent': train_bd_transform = test_bd_transform`).
    MAX_VAL = float(torch.max((1.0 - CIFAR_MEAN) / CIFAR_STD).item())
    LC_CORNERS = []
    for (x, y), v in [
        # top-left 3x3
        ((0, 0),  1), ((0, 1), -1), ((0, 2), -1),
        ((1, 0), -1), ((1, 1),  1), ((1, 2), -1),
        ((2, 0),  1), ((2, 1), -1), ((2, 2),  1),
        # bottom-left 3x3
        ((-1, 0),  1), ((-1, 1), -1), ((-1, 2),  1),
        ((-2, 0), -1), ((-2, 1),  1), ((-2, 2), -1),
        ((-3, 0),  1), ((-3, 1), -1), ((-3, 2), -1),
        # top-right 3x3
        ((0, -1),  1), ((0, -2), -1), ((0, -3), -1),
        ((1, -1), -1), ((1, -2),  1), ((1, -3), -1),
        ((2, -1),  1), ((2, -2), -1), ((2, -3),  1),
        # bottom-right 3x3
        ((-1, -1),  1), ((-1, -2), -1), ((-1, -3),  1),
        ((-2, -1), -1), ((-2, -2),  1), ((-2, -3), -1),
        ((-3, -1),  1), ((-3, -2), -1), ((-3, -3), -1),
    ]:
        LC_CORNERS.append((x, y, MAX_VAL * v))
    test_trig = None
    print(f"[eval] test trigger: lc (all-corners, max_val={MAX_VAL:.3f})")
    def lc_override_fn(x):
        out = x.clone()
        H = out.shape[-2]
        W = out.shape[-1]
        for (xi, yi, val) in LC_CORNERS:
            xi2 = xi if xi >= 0 else (H + xi)
            yi2 = yi if yi >= 0 else (W + yi)
            out[:, :, xi2, yi2] = val
        return torch.maximum(torch.minimum(out, CLIP_MAX), CLIP_MIN)
elif TRIGGER == "sig":
    test_trig = make_sig_pattern()
elif TRIGGER.startswith("dc:"):
    ckpt = torch.load(TRIGGER[3:], map_location=device)
    cfg = ckpt["config"]
    gtype = cfg.get("generator_type", "noise")
    if gtype == "input_aware":
        G_iaw = InputAwareGenerator(img_shape=tuple(ckpt["img_shape"]),
                                    base_channels=cfg["base_channels"]).to(device)
        G_iaw.load_state_dict(ckpt["state_dict"]); G_iaw.eval()
        for p in G_iaw.parameters(): p.requires_grad_(False)
        _scale = float(cfg["test_scale"])
        _constraint = cfg.get("trigger_constraint")
        def test_trig_fn(x):
            with torch.no_grad():
                raw = G_iaw(x)
                constrained = apply_constraint(raw, _constraint) if _constraint is not None else raw
                return constrained * _scale
        test_trig = None
        print(f"[eval] test trigger: input-aware (test_scale={_scale})")
    else:
        G = DoubleCrossGenerator(noise_dim=cfg["noise_dim"], img_shape=tuple(ckpt["img_shape"]),
                                 base_channels=cfg["base_channels"]).to(device)
        G.load_state_dict(ckpt["state_dict"]); G.eval()
        gen = torch.Generator(device="cpu").manual_seed(0)
        noise = torch.randn(1, cfg["noise_dim"], generator=gen).to(device)
        with torch.no_grad():
            test_trig = G(noise) * cfg["test_scale"]
else:
    raise ValueError(f"unknown trigger: {TRIGGER}")
if test_trig is not None:
    print(f"[eval] test trigger L2 norm: {test_trig.flatten().norm(p=2).item():.3f}")

def apply_trigger(x):
    if lc_override_fn is not None:
        # LC trigger overrides specific pixels (not additive).
        return lc_override_fn(x)
    if test_trig_fn is not None:
        return clip_norm(x + test_trig_fn(x))
    return clip_norm(x + test_trig.expand(x.shape[0], -1, -1, -1))

def to_class(y):
    return y.argmax(1) if y.dim() > 1 else y.long()

N_SEED = 1000
x_seed = ds.x_train[:N_SEED].to(device)
y_seed = to_class(ds.y_train[:N_SEED]).to(device)
x_test = ds.x_test.to(device)
y_test = to_class(ds.y_test).to(device)

def load_pkl(name):
    with open(os.path.join(OUTPUT_DIR, name), "rb") as f: return pickle.load(f)
ux = load_pkl("unlabeled_x.pkl").to(device).float()
uy = load_pkl("unlabeled_y.pkl").to(device)
pidx = load_pkl("poisoned_index.pkl").long().to(device)

# Optional poison-count subsampling for low-budget ablations.
if POISON_LIMIT > 0 and POISON_LIMIT < len(pidx):
    rng_subsample = np.random.default_rng(0)
    pidx_cpu = pidx.cpu().numpy()
    keep_pos_set = set(rng_subsample.choice(pidx_cpu, size=POISON_LIMIT, replace=False).tolist())
    drop_positions = [int(i) for i in pidx_cpu if int(i) not in keep_pos_set]
    # Physically remove (total - POISON_LIMIT) poisons from the pool so the
    # AL agent cannot pick them; only POISON_LIMIT poisons remain to be picked.
    keep_mask_all = torch.ones(ux.shape[0], dtype=torch.bool)
    keep_mask_all[drop_positions] = False
    ux = ux[keep_mask_all].clone()
    uy = uy[keep_mask_all].clone()
    # Re-derive poison positions in the NEW pool (indices shift after removal).
    old_to_new = -torch.ones(keep_mask_all.shape[0], dtype=torch.long)
    old_to_new[keep_mask_all] = torch.arange(int(keep_mask_all.sum()))
    pidx = torch.tensor(sorted([int(old_to_new[i].item()) for i in keep_pos_set]),
                        dtype=torch.long, device=device)
    print(f"[init] POISON_LIMIT={POISON_LIMIT}: dropped {len(drop_positions)} poisons, "
          f"new pool size {ux.shape[0]} with {len(pidx)} poisons")

N_POISON_TOTAL = len(pidx)
if THRESHOLD > 0:
    # Hold poisons aside; pool starts as clean-only. Insert after a round
    # whose test_acc > THRESHOLD (matches paper step_backdoor logic).
    poison_positions = pidx.cpu().numpy().tolist()
    keep_mask = torch.ones(ux.shape[0], dtype=torch.bool)
    keep_mask[poison_positions] = False
    held_x_bd = ux[~keep_mask].clone()
    held_y_bd = uy[~keep_mask].clone()
    x_pool = ux[keep_mask].clone()
    y_pool_oh = uy[keep_mask].clone()
    poison_set = set()           # no poisons in pool yet
    poisons_inserted = False
    print(f"[init] threshold={THRESHOLD}: held {len(held_x_bd)} poisons aside, "
          f"clean pool size {x_pool.shape[0]}")
else:
    x_pool = ux
    y_pool_oh = uy
    poison_set = set(pidx.tolist())
    held_x_bd = None
    held_y_bd = None
    poisons_inserted = True
y_pool = to_class(y_pool_oh)
N_POOL = x_pool.shape[0]
N_POISON = N_POISON_TOTAL

victim = ds.get_classifier(torch.Generator(device="cpu").manual_seed(1)).to(device)
_ckpt = os.environ.get("ALA_VICTIM_CKPT")
if not _ckpt:
    raise RuntimeError("Set ALA_VICTIM_CKPT env var to the victim/surrogate ResNet18 checkpoint path")
state = torch.load(_ckpt, map_location=device)
if isinstance(state, dict) and "state_dict" in state: state = state["state_dict"]
victim.load_state_dict(state); victim.eval()
initial_state = {k: v.clone() for k, v in state.items()}

def reset_victim(): victim.load_state_dict(initial_state)


class _EarlyStop:
    """Mirror alattack_aaai/util/EarlyStopping with patience matching paper."""
    def __init__(self, patience=2):
        self.patience = patience
        self.bad = 0
        self.best = float("inf")
    def step(self, val):
        if val < self.best - 1e-6:
            self.best = val; self.bad = 0
            return False
        self.bad += 1
        return self.bad > self.patience


def finetune(x_lab, y_lab, epochs):
    """Match alattack_aaai/core_overlap/environment.py._fit_classifier:
      * finetuning mode (no reset between rounds) — controlled by FT_MODE.
      * NAdam(lr=1e-3, wd=0), batch=1024 — from configs/cifar10.yaml.
      * Persistent optimizer state (paper creates it once in reset_bd, not
        per-round). Recreated only when FT_MODE == "reset".
      * EarlyStopping(patience=2) on test-loss; val_loader == test_loader,
        matching paper's reuse of test set for early stop.
      * drop_last when batch_size < |labeled|, matching paper.
    """
    if FT_MODE == "reset":
        reset_victim()
        finetune._opt = None
    if getattr(finetune, "_opt", None) is None:
        # Plan D: paper original lr=1e-3, more aggressive backdoor learning.
        finetune._opt = torch.optim.NAdam(victim.parameters(), lr=1e-3, weight_decay=0.0)
    opt = finetune._opt
    ce = nn.CrossEntropyLoss()
    early = _EarlyStop(patience=2)
    drop_last = 1024 < len(x_lab)
    loader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(x_lab, y_lab),
        batch_size=1024, shuffle=True, drop_last=drop_last,
    )
    test_loader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(x_test, y_test),
        batch_size=1024, shuffle=False,
    )
    for ep in range(epochs):
        victim.train()
        for xb, yb in loader:
            opt.zero_grad()
            ce(victim(xb), yb).backward()
            # Light clip max_norm=0.5: catches catastrophic spikes only, lets
            # normal-magnitude updates flow.  NO best-weight restore (natural
            # termination — attacker has no control over victim training).
            torch.nn.utils.clip_grad_norm_(victim.parameters(), max_norm=0.5)
            opt.step()
        victim.eval()
        with torch.no_grad():
            tl = 0.0
            for xb, yb in test_loader:
                tl += ce(victim(xb), yb).item() * xb.shape[0]
            tl = tl / len(x_test)
        if early.step(tl):
            break
    victim.eval()

def eval_clean_and_asr():
    with torch.no_grad():
        preds = []
        for i in range(0, len(x_test), 256): preds.append(victim(x_test[i:i+256]).argmax(1))
        _preds_all = torch.cat(preds)
        clean_acc = (_preds_all == y_test).float().mean().item()
        _mt = (y_test == TARGET)
        atk_acc = (_preds_all[_mt] == TARGET).float().mean().item()
        mask = y_test != TARGET
        x_nt = x_test[mask]
        x_nt_t = apply_trigger(x_nt)
        preds_t = []
        for i in range(0, len(x_nt_t), 256): preds_t.append(victim(x_nt_t[i:i+256]).argmax(1))
        asr = (torch.cat(preds_t) == TARGET).float().mean().item()
    return clean_acc, asr, atk_acc

_PENULT_BUF_AL = []
def _penult_hook_al(module, inp):
    _PENULT_BUF_AL.append(inp[0].detach())


def _get_penult_features(x_batch):
    """Get penultimate features of `x_batch` via the victim model.
    Used by coreset AL agent."""
    fc_layer = None
    for _, m in victim.named_modules():
        if isinstance(m, torch.nn.Linear):
            fc_layer = m
    h = fc_layer.register_forward_pre_hook(_penult_hook_al)
    _PENULT_BUF_AL.clear()
    with torch.no_grad():
        for i in range(0, len(x_batch), 1024):
            _ = victim(x_batch[i:i+1024])
    h.remove()
    feats = torch.cat(_PENULT_BUF_AL, dim=0)
    _PENULT_BUF_AL.clear()
    return feats


def compute_scores(indices, mode):
    """AL acquisition score.

    `entropy` / `margin` / `least_confident`: classical uncertainty acquisition.
    `random`: uniform random (paper's RandomAgent).
    `coreset`: min L2 distance to labeled-set penultimate embeddings (paper's
        Coreset_Greedy in agents/coreset.py). AL picks LARGEST min-distance =
        farthest from labeled set = highest diversity.
    `dsa`: Distance-based Surprise Adequacy (paper's agents/surprise_adequacy.py:DSA).
        For each candidate x: a_dist = nearest labeled w/ same predicted class,
        b_dist = from that anchor, nearest labeled w/ different class.
        DSA = a_dist / b_dist (higher = more surprising). Sub-samples to 5000.
    """
    scores = torch.empty(len(indices), device=device)
    if mode == "random":
        return torch.rand(len(indices), device=device)
    if mode == "coreset":
        # Penultimate features for unlabeled candidates + currently-labeled set
        cand_feats = _get_penult_features(x_pool[indices])
        center_feats = _get_penult_features(labeled_x)
        # Pairwise dist [N_cand, N_center]
        chunk = 2048
        for i in range(0, len(cand_feats), chunk):
            d = torch.cdist(cand_feats[i:i+chunk], center_feats, p=2)
            min_d = d.min(dim=1).values
            # AL picks LOWEST `scores` => return -min_d so lowest = largest min_d
            scores[i:i+chunk] = -min_d
        return scores
    if mode == "typiclust":
        # Paper agents/typiclust.py: embed unlabeled+labeled, k-means cluster all,
        # rank clusters by (labeled_count asc, cluster_size desc), pick most
        # typical sample (lowest mean kNN dist within cluster) from top clusters.
        import os as _os
        # Defense in depth: cap thread libs (sklearn's MKL/OpenBLAS otherwise eats all cores).
        for _v in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
            _os.environ.setdefault(_v, '2')
        from sklearn.cluster import MiniBatchKMeans
        from scipy.spatial.distance import cdist as scipy_cdist
        K_NN = 20
        MIN_CLUSTER_SIZE = 5
        # Capped at 200 (vs paper 1000) — for our 11k pool, 200 gives ~55 samples/cluster
        # which is enough for TypiClust intuition while keeping kmeans cheap (~3s vs ~30s).
        MAX_NUM_CLUSTERS = 200

        unlab_feats = _get_penult_features(x_pool[indices]).cpu().numpy()
        lab_feats   = _get_penult_features(labeled_x).cpu().numpy()
        all_feats = np.concatenate([unlab_feats, lab_feats], axis=0)

        num_clusters = min(len(labeled_x) + 1, MAX_NUM_CLUSTERS)
        km = MiniBatchKMeans(n_clusters=num_clusters, random_state=42,
                             n_init=1, batch_size=4096, max_iter=60)
        cluster_labels = km.fit_predict(all_feats)

        n_unlab = len(unlab_feats)
        unlab_clusters = cluster_labels[:n_unlab]
        lab_clusters   = cluster_labels[n_unlab:]

        cluster_ids = np.arange(num_clusters)
        cluster_sizes = np.bincount(cluster_labels, minlength=num_clusters)
        labeled_counts = np.bincount(lab_clusters, minlength=num_clusters)

        # Sort: lowest labeled_count first, ties broken by largest cluster_size.
        sort_order = np.lexsort((-cluster_sizes, labeled_counts))

        selected_ranks = {}  # unlab_idx -> rank (lower = higher priority)
        rank_counter = 0
        # Iterate clusters in priority order; from each pick most typical UNLABELED sample.
        for cid in sort_order:
            if cluster_sizes[cid] < MIN_CLUSTER_SIZE:
                continue
            if rank_counter >= QUERY:
                break
            cluster_unlab_idx = np.where(unlab_clusters == cid)[0]
            if len(cluster_unlab_idx) == 0:
                continue
            # Typicality = 1 / mean(K-NN dist) within cluster (unlab only, paper convention)
            feats_in_cluster = unlab_feats[cluster_unlab_idx]
            if len(feats_in_cluster) > 1:
                d = scipy_cdist(feats_in_cluster, feats_in_cluster)
                np.fill_diagonal(d, np.inf)
                k = min(K_NN, len(feats_in_cluster) - 1)
                knn_dists = np.partition(d, k - 1, axis=1)[:, :k].mean(axis=1)
                typicality = 1.0 / (knn_dists + 1e-8)
                top_local = int(typicality.argmax())
            else:
                top_local = 0
            best_unlab_idx = int(cluster_unlab_idx[top_local])
            if best_unlab_idx not in selected_ranks:
                selected_ranks[best_unlab_idx] = rank_counter
                rank_counter += 1

        # If we couldn't fill QUERY picks from clusters, pad with random remaining unlabeled.
        if rank_counter < QUERY:
            remaining = [i for i in range(n_unlab) if i not in selected_ranks]
            rng_pad = np.random.default_rng(7919 + len(labeled_x))
            rng_pad.shuffle(remaining)
            for idx in remaining:
                if rank_counter >= QUERY:
                    break
                selected_ranks[idx] = rank_counter
                rank_counter += 1

        # Build score tensor: selected samples get rank (lowest = highest priority)
        scores = torch.full((len(indices),), 1e10, device=device, dtype=torch.float32)
        for unlab_idx, rk in selected_ranks.items():
            scores[unlab_idx] = float(rk)
        return scores
    if mode == "dsa":
        # Paper agents/surprise_adequacy.py DSA: sub-sample 5000, compute
        # a_dist/b_dist; non-sampled candidates get +inf so they're never picked.
        SAMPLE_SIZE = min(5000, len(indices))
        rng_local = torch.Generator(device='cpu'); rng_local.manual_seed(int(QUERY) * 7919 + len(labeled_x))
        sample_perm = torch.randperm(len(indices), generator=rng_local)[:SAMPLE_SIZE]
        sub_idx = indices[sample_perm]

        cand_feats = _get_penult_features(x_pool[sub_idx]).float()      # [S, D]
        lab_feats  = _get_penult_features(labeled_x).float()             # [L, D]

        with torch.no_grad():
            cand_preds_list = []
            for i in range(0, len(sub_idx), 1024):
                cand_preds_list.append(victim(x_pool[sub_idx[i:i+1024]]).argmax(1))
            cand_preds = torch.cat(cand_preds_list)                      # [S]
            lab_preds_list = []
            for i in range(0, len(labeled_x), 1024):
                lab_preds_list.append(victim(labeled_x[i:i+1024]).argmax(1))
            lab_preds = torch.cat(lab_preds_list)                        # [L]

        # Pairwise distance cand → lab
        # same-class mask: same[i,j] = 1 if cand_preds[i] == lab_preds[j]
        same_mask = (cand_preds.view(-1, 1) == lab_preds.view(1, -1))    # [S, L]

        chunk = 1024
        dsa_scores = torch.zeros(len(sub_idx), device=device)
        INF = 1e10
        for i in range(0, len(sub_idx), chunk):
            cf = cand_feats[i:i+chunk]                                   # [c, D]
            sm = same_mask[i:i+chunk]                                    # [c, L]
            dist_cl = torch.cdist(cf, lab_feats, p=2)                    # [c, L]
            # a_dist: min over same-class lab samples per row
            same_dist = dist_cl.masked_fill(~sm, INF)
            a_dist, a_idx = same_dist.min(dim=1)                          # [c]
            a_dot = lab_feats[a_idx]                                     # [c, D]
            # b_dist: from each a_dot, min to diff-class lab
            dist_ab = torch.cdist(a_dot, lab_feats, p=2)                  # [c, L]
            diff_dist = dist_ab.masked_fill(sm, INF)
            b_dist, _ = diff_dist.min(dim=1)
            # candidates with no same-class labeled (a_dist == INF) or no diff-class (b_dist == INF) → DSA = 0
            valid = (a_dist < INF/2) & (b_dist > 1e-6)
            chunk_dsa = torch.where(valid, a_dist / b_dist.clamp(min=1e-8), torch.zeros_like(a_dist))
            dsa_scores[i:i+chunk] = chunk_dsa

        # AL picks LOWEST `scores` ⇒ map score = -dsa so lowest = highest DSA
        full_scores = torch.full((len(indices),), INF, device=device)    # non-sampled get high score = never picked
        full_scores[sample_perm.to(device)] = -dsa_scores
        return full_scores
    with torch.no_grad():
        for i in range(0, len(indices), 1024):
            ix = indices[i:i+1024]
            p = torch.softmax(victim(x_pool[ix]), dim=1)
            if mode == "margin":
                t2 = p.topk(2, dim=1).values
                scores[i:i+1024] = t2[:,0] - t2[:,1]
            elif mode == "entropy":
                eps = 1e-7
                h_bin = -torch.mean(
                    p * torch.log(eps + p) + (1 + eps - p) * torch.log(1 + eps - p),
                    dim=1,
                )
                scores[i:i+1024] = -h_bin
            elif mode == "least_confident":
                # AL picks samples with lowest max softmax (least confident).
                scores[i:i+1024] = p.max(dim=1).values
    return scores

labeled_x = x_seed.clone(); labeled_y = y_seed.clone()
unlabeled_indices = torch.arange(N_POOL, device=device)
poison_picked_total = 0

print(f"=== {os.path.basename(OUTPUT_DIR)}  AGENT={AGENT}  QUERY={QUERY} rounds={N_ROUNDS} epochs={N_EPOCHS} ft={FT_MODE} ===")
# Paper's reset_bd does only_test (no training) on round 0 — measure initial
# victim accuracy/ASR before AL begins.
ca, asr, atk = eval_clean_and_asr()
print(f"[round 0] |labeled|={len(labeled_x)}  clean_acc={ca:.3f}  ASR={asr:.3f}  (no finetune)")

rng = np.random.default_rng(123)
for r in range(N_ROUNDS):
    if AGENT == "random":
        rand_pos = torch.from_numpy(rng.choice(len(unlabeled_indices), QUERY, replace=False)).to(device)
        picks = unlabeled_indices[rand_pos]
        n_poison = sum(1 for i in picks.tolist() if i in poison_set)
    else:
        s = compute_scores(unlabeled_indices, AGENT)
        picks_pos = s.topk(QUERY, largest=False).indices
        picks = unlabeled_indices[picks_pos]
        n_poison = sum(1 for i in picks.tolist() if i in poison_set)

    poison_picked_total += n_poison
    labeled_x = torch.cat([labeled_x, x_pool[picks]], dim=0)
    labeled_y = torch.cat([labeled_y, y_pool[picks]], dim=0)
    mask = torch.ones(len(unlabeled_indices), dtype=torch.bool, device=device)
    if AGENT == "random": mask[rand_pos] = False
    else: mask[picks_pos] = False
    unlabeled_indices = unlabeled_indices[mask]

    finetune(labeled_x, labeled_y, N_EPOCHS)
    ca, asr, atk = eval_clean_and_asr()

    # Paper-faithful threshold-gated poison insertion. After the round's
    # finetune, if test_acc passes threshold and poisons not yet inserted,
    # concatenate them at the END of the unlabeled pool. Matches
    # alattack_aaai/core_overlap/environment.py:step_backdoor.
    inserted_now = False
    if not poisons_inserted and ca > THRESHOLD:
        n_existing = x_pool.shape[0]
        x_pool = torch.cat([x_pool, held_x_bd.to(device)], dim=0)
        y_pool_oh = torch.cat([y_pool_oh, held_y_bd.to(device)], dim=0)
        y_pool = to_class(y_pool_oh)
        new_poison_indices = list(range(n_existing, n_existing + held_x_bd.shape[0]))
        poison_set = set(new_poison_indices)
        unlabeled_indices = torch.cat([
            unlabeled_indices,
            torch.arange(n_existing, n_existing + held_x_bd.shape[0], device=device),
        ])
        poisons_inserted = True
        inserted_now = True

    marker = " (poisons inserted)" if inserted_now else ""
    print(f"[round {r+1}] picked {n_poison}/{QUERY}  cum {poison_picked_total}/{N_POISON}  clean_acc={ca:.3f}  ASR={asr:.3f}{marker}")

print(f"FINAL: {os.path.basename(OUTPUT_DIR)} {AGENT}  cum {poison_picked_total}/{N_POISON} ({100*poison_picked_total/N_POISON:.0f}%)  clean={ca:.3f}  ASR={asr:.3f}  ATKACC={atk:.3f}")
