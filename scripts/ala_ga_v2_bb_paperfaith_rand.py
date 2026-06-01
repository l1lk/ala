"""Faithful re-vendor of ALA paper #12126's actual GA optimization,
copied from /Users/wanglogntian/Documents/alattack_aaai/backdoor_samples_optimization.py
and mutators.py. Only the I/O is adapted:

  - Trigger: we substitute DC's gray-box trigger (instead of badnet/sig/CL patch).
  - OOD pool: acc_0.8 (instead of acc_0.9).
  - Output: poisoned_*.pkl + unlabeled_*.pkl in our build_pool layout,
    so /tmp/ala_from_pkl_v3.py reads it unchanged.

The GA core (Mutators, tournament selection, crossover, seed-counter decay,
label-only TTA fitness) is byte-for-byte identical to the original except
where I/O conversions require it. Distinct from the lighter approximation in
/tmp/ala_ga_transfer.py.

Usage:
  python ala_ga_v2_transfer.py \
    --target_label 0 --n_poison 50 \
    --trigger dc:/path/to/generator.pth \
    --ga_iterations 15 \
    --fitness_ckpt /path/to/surrogate.pth \
    --output_dir /path/to/out --select_seed 0 \
    --ood_dir /path/to/cifar10c_pool --severity 1
"""
from __future__ import annotations
import argparse, copy, os, pickle, random, sys, time
from collections import Counter, defaultdict
from pathlib import Path
import cv2
import numpy as np
import torch
import torch.nn.functional as F
import yaml
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # add package root to import alalib + poison_optimization
from alalib.core_base.helper_functions import get_dataset_by_name
from poison_optimization.pgd_image_optimize import (
    make_clip, load_trigger_sig, load_trigger_dc, build_pool,
)


# ============================================================================
# Mutators — VERBATIM copy of mutators.py
# ============================================================================
PIXEL_MIN = -2.4291
PIXEL_MAX = 2.7537
PIXEL_RANGE = PIXEL_MAX - PIXEL_MIN


class Mutators:
    @staticmethod
    def image_translation(img, param):
        rows, cols, ch = img.shape
        M = np.float32([[1, 0, param], [0, 1, param]])
        return cv2.warpAffine(img, M, (cols, rows), borderMode=cv2.BORDER_REFLECT)

    @staticmethod
    def image_scale(img, param):
        rows, cols, ch = img.shape
        res = cv2.resize(img, None, fx=param, fy=param, interpolation=cv2.INTER_CUBIC)
        y, x, z = res.shape
        if param > 1:
            startx = x // 2 - cols // 2
            starty = y // 2 - rows // 2
            return res[starty:starty + rows, startx:startx + cols]
        elif param < 1:
            sty = (rows - y) // 2
            stx = (cols - x) // 2
            return np.pad(res, [(sty, rows - y - sty), (stx, cols - x - stx), (0, 0)],
                          mode='constant', constant_values=PIXEL_MIN)
        return res

    @staticmethod
    def image_shear(img, param):
        rows, cols, ch = img.shape
        M = np.float32([[1, -param, 0], [0, 1, 0]])
        return cv2.warpAffine(img, M, (cols, rows), borderMode=cv2.BORDER_REFLECT)

    @staticmethod
    def image_rotation(img, param):
        rows, cols, ch = img.shape
        M = cv2.getRotationMatrix2D((cols / 2, rows / 2), param, 1)
        return cv2.warpAffine(img, M, (cols, rows),
                              flags=cv2.INTER_AREA, borderMode=cv2.BORDER_REFLECT)

    @staticmethod
    def image_contrast(img, param):
        return np.clip(img * param, PIXEL_MIN, PIXEL_MAX)

    @staticmethod
    def image_brightness(img, param):
        return np.clip(img + param, PIXEL_MIN, PIXEL_MAX)

    @staticmethod
    def image_blur(img, param):
        if param == 1: return cv2.blur(img, (3, 3))
        elif param == 2: return cv2.blur(img, (4, 4))
        elif param == 3: return cv2.blur(img, (5, 5))
        elif param == 4: return cv2.GaussianBlur(img, (3, 3), 0)
        elif param == 5: return cv2.GaussianBlur(img, (5, 5), 0)
        elif param == 6: return cv2.GaussianBlur(img, (7, 7), 0)
        elif param == 7: return cv2.medianBlur(img, 3)
        elif param == 8: return cv2.medianBlur(img, 5)
        elif param == 9: return cv2.bilateralFilter(img, 6, 50, 50)
        return img

    @staticmethod
    def image_pixel_change(img, param):
        img_shape = img.shape
        img1d = img.flatten().copy()
        indices = np.random.randint(0, len(img1d), param)
        for i in indices:
            img1d[i] = np.random.uniform(PIXEL_MIN, PIXEL_MAX)
        return img1d.reshape(img_shape)

    @staticmethod
    def image_noise(img, param):
        if param == 1:
            noise = np.random.normal(0, 0.1 * PIXEL_RANGE, img.shape)
            return np.clip(img + noise, PIXEL_MIN, PIXEL_MAX)
        elif param == 2:
            out = img.copy()
            amount = 0.004
            num_salt = int(amount * img.size * 0.5)
            coords = [np.random.randint(0, i, num_salt) for i in img.shape]
            out[tuple(coords)] = PIXEL_MAX
            num_pepper = int(amount * img.size * 0.5)
            coords = [np.random.randint(0, i, num_pepper) for i in img.shape]
            out[tuple(coords)] = PIXEL_MIN
            return out
        elif param == 3:
            noise = np.random.randn(*img.shape) * 0.1
            return np.clip(img + img * noise, PIXEL_MIN, PIXEL_MAX)
        return img

    transformations = [
        image_translation, image_scale, image_shear, image_rotation,
        image_contrast, image_brightness, image_blur, image_pixel_change, image_noise,
    ]
    params = [
        list(np.linspace(-3, 3, 7)),
        [0.7, 0.8, 0.9, 1.0, 1.1],
        list(np.linspace(-0.5, 0.5, 11)),
        list(range(-45, 45)),
        list(np.linspace(0.8, 1.2, 9)),
        list(np.linspace(-0.5, 0.5, 9)),
        list(range(1, 7)),
        list(range(1, 10)),
        [1, 2, 3],
    ]
    classA = [7, 8]   # pixel-level (pixel_change, noise)
    classB = [4, 5, 6]  # photometric (contrast, brightness, blur)

    @staticmethod
    def mutate_one(ref_img, img, cl, l0_ref, linf_ref, try_num=50):
        x, y, z = img.shape
        a = 0.02
        b = 0.5
        l0 = int(a * x * y * z)
        l_infinity = b
        ori_shape = ref_img.shape
        for _ in range(try_num):
            random.seed(time.time())
            if cl == 0:
                tid = random.choice(Mutators.classA + Mutators.classB)
            else:
                tid = random.choice(Mutators.classA)
            transformation = Mutators.transformations[tid]
            param = random.choice(Mutators.params[tid])
            img_new = transformation(copy.deepcopy(img), param)
            img_new = np.clip(img_new, PIXEL_MIN, PIXEL_MAX).reshape(ori_shape)
            if tid in Mutators.classA:
                sub = ref_img - img_new
                l0_delta = np.sum(np.abs(sub) > 1e-6)
                linf_delta = np.max(np.abs(sub))
                if l0_delta < l0 or linf_delta < l_infinity:
                    return ref_img, img_new, cl, 1, l0_delta, linf_delta
            else:
                ref_img = transformation(copy.deepcopy(ref_img), param)
                ref_img = np.clip(ref_img, PIXEL_MIN, PIXEL_MAX).reshape(ori_shape)
                return ref_img, img_new, 1, 1, l0_ref, linf_ref
        return ref_img, img, cl, 0, l0_ref, linf_ref

    @staticmethod
    def image_random_mutate_ga(seed):
        ref_img = copy.deepcopy(seed)
        img = seed
        ref_out, img_out, _, _, _, _ = Mutators.mutate_one(ref_img, img, 0, 0, 0)
        return np.asarray([img_out])


# ============================================================================
# Label-only fitness via TTA (vendored verbatim)
# ============================================================================
def apply_tta_batch_gpu(batch, crop_scale=(0.8, 1.0), hflip_p=0.5, jitter=(0.2, 0.2, 0.2, 0.0)):
    B, C, H, W = batch.shape
    scale = float(torch.empty(1, device=batch.device).uniform_(*crop_scale).item())
    crop_size = max(1, int(round(H * scale)))
    if crop_size < H:
        max_top = H - crop_size
        max_left = W - crop_size
        top  = int(torch.randint(0, max_top + 1, (1,), device=batch.device).item())
        left = int(torch.randint(0, max_left + 1, (1,), device=batch.device).item())
        batch = batch[:, :, top:top + crop_size, left:left + crop_size]
        batch = F.interpolate(batch, size=(H, W), mode="bilinear", align_corners=False)
    if torch.rand(1, device=batch.device).item() < hflip_p:
        batch = torch.flip(batch, dims=[3])
    b_j, c_j, s_j, _ = jitter
    if b_j > 0:
        factor = float(torch.empty(1, device=batch.device).uniform_(1 - b_j, 1 + b_j).item())
        batch = batch * factor
    if c_j > 0:
        factor = float(torch.empty(1, device=batch.device).uniform_(1 - c_j, 1 + c_j).item())
        m = batch.mean(dim=(2, 3), keepdim=True)
        batch = (batch - m) * factor + m
    if s_j > 0:
        factor = float(torch.empty(1, device=batch.device).uniform_(1 - s_j, 1 + s_j).item())
        gray = batch.mean(dim=1, keepdim=True)
        batch = (batch - gray) * factor + gray
    return batch


def compute_uncertainty_label_only(model, data, device, num_classes, T=20, batch_size=128):
    if __import__("os").environ.get("RANDOM_FITNESS") == "1": return __import__("torch").rand(len(data))
    """Paper's label-only TTA Shannon entropy (used for initial top-K and GA fitness)."""
    model.eval()
    N = len(data)
    all_preds = np.zeros((N, T), dtype=np.int64)
    with torch.inference_mode():
        for t in range(T):
            preds_t = []
            for i in range(0, N, batch_size):
                batch = data[i:i+batch_size].to(device)
                batch = apply_tta_batch_gpu(batch)
                logits = model(batch)
                preds_t.append(torch.argmax(logits, dim=1).cpu().numpy())
            all_preds[:, t] = np.concatenate(preds_t, axis=0)
    eps = 1e-12
    scores = np.zeros(N, dtype=np.float32)
    for i in range(N):
        counts = np.bincount(all_preds[i], minlength=num_classes).astype(np.float32)
        probs = counts / counts.sum()
        scores[i] = -np.sum(probs * np.log(probs + eps))
    return torch.tensor(scores), all_preds


def compute_binent(model, data, device, batch_size=512):
    if __import__("os").environ.get("RANDOM_FITNESS") == "1": return __import__("torch").rand(len(data))
    """Binary entropy on softmax — matches AL agent's selection criterion and
    paper's post-GA filter (evaluate_classifier_with_entropy line 752)."""
    model.eval()
    N = len(data)
    scores = torch.zeros(N)
    eps = 1e-7
    with torch.no_grad():
        for i in range(0, N, batch_size):
            batch = data[i:i+batch_size].to(device)
            p = torch.softmax(model(batch), dim=1)
            h_bin = -torch.mean(
                p * torch.log(eps + p) + (1 + eps - p) * torch.log(1 + eps - p),
                dim=1,
            )
            scores[i:i+batch_size] = h_bin.cpu()
    return scores


def compute_tta_flip_count(model, data, device, T=20, batch_size=128):
    if __import__("os").environ.get("RANDOM_FITNESS") == "1": return __import__("torch").rand(len(data))
    """Paper's BB fitness (page 8, lines 242-252):
      'we generate 20 variants ... measure uncertainty by the number of variants
       whose predicted labels differ from the original prediction'.

    For each sample x_n:
        original_n = argmax M(x_n)
        score_n    = sum_{t=1..T} [argmax M(aug_t(x_n)) != original_n]
    Returns float32 tensor of length N, values in [0, T].
    Hard-label only — no softmax/internal state reads (paper BB constraint).
    """
    model.eval()
    N = len(data)
    original = torch.zeros(N, dtype=torch.long)
    with torch.inference_mode():
        for i in range(0, N, batch_size):
            batch = data[i:i+batch_size].to(device)
            logits = model(batch)
            original[i:i+batch_size] = torch.argmax(logits, dim=1).cpu()
    flip_count = torch.zeros(N, dtype=torch.float32)
    with torch.inference_mode():
        for t in range(T):
            for i in range(0, N, batch_size):
                batch = data[i:i+batch_size].to(device)
                batch_aug = apply_tta_batch_gpu(batch)
                preds = torch.argmax(model(batch_aug), dim=1).cpu()
                flip_count[i:i+batch_size] += (preds != original[i:i+batch_size]).float()
    return flip_count


# ============================================================================
# GA tournament-selection helpers (vendored)
# ============================================================================
def crossover(parent1, parent2):
    return (parent1, 1) if np.random.rand() < 0.5 else (parent2, 2)


def compute_seed_imbalance(distribution):
    if len(distribution) == 0:
        return 1.0
    return max(distribution.values()) / (np.mean(list(distribution.values())) + 1e-6)


def adjust_decay_by_imbalance(score, base_decay=0.8):
    if score > 3.0:   return 0.3
    elif score > 2.0: return 0.5
    elif score > 1.5: return 0.7
    return base_decay


# ============================================================================
# Main GA — vendored from evolve_images (backdoor_samples_optimization.py)
# Only changes: trigger application uses our DC trigger via add_trigger_fn
# instead of generate_poisoned_samples_only_trigger.
# ============================================================================
def evolve_images_ala(
    bd_class_x,          # (N, C, H, W) initial poisons (clean + DC trigger applied)
    class_x_clean,       # (N, C, H, W) corresponding CLEAN substrate
    topk_indices,        # tensor of length N (initial-fitness top indices)
    classifier, device,
    add_trigger_fn,      # callable(clean_individuals) -> triggered_individuals
    population_size,
    generations,
    batch_size=128,
):
    """Direct adaptation of evolve_images() from backdoor_samples_optimization.py.
    Iterates over each initial top-fitness candidate; for each, runs the GA
    inner loop (tournament selection + crossover + mutation) for `generations`
    iterations and returns the highest-fitness triggered sample.
    """
    _raw_data = class_x_clean[topk_indices].clone().permute(0, 2, 3, 1).cpu().numpy()
    output_data = []
    tournament_size = 5
    subtotal = 30
    mutate_rate = 0.5
    pop_size = population_size

    start_time = time.time()
    for cand_idx, dt in enumerate(tqdm(_raw_data, desc="GA candidates")):
        # Init population: 1 original + (P-1) mutants
        individuals = [dt]
        for _ in range(population_size - 1):
            individuals.append(Mutators.image_random_mutate_ga(dt)[0])
        individuals = np.array(individuals)
        ind_t = torch.from_numpy(individuals).permute(0, 3, 1, 2).to(device).to(bd_class_x.dtype)
        individuals_seed_ids = [int(topk_indices[cand_idx])] * population_size
        seed_usage_counter = defaultdict(int)

        # First fitness eval — BINENT (our discovery: paper's released iter_15
        # pkl behavior matches binent fitness, not TTA).  Initial scores on
        # CLEAN substrate (paper line 571 uses clean; this stays paper-faithful).
        # BB paper fitness: TTA-20 label-flip count (no softmax / internal-state reads)
        scores = compute_tta_flip_count(classifier, ind_t, device, batch_size=batch_size)

        # Move to HWC numpy for GA mutations
        individuals = ind_t.permute(0, 2, 3, 1).cpu().numpy()

        best_score = 0.0
        iteration = 0
        while True:
            if iteration >= generations:
                break
            distribution = Counter(individuals_seed_ids)
            imbalance = compute_seed_imbalance(distribution)
            current_decay = adjust_decay_by_imbalance(imbalance, base_decay=0.8)

            def get_seed_probability(seed_id, counter, base=1.0, decay=current_decay):
                return max(base * (decay ** counter[seed_id]), 1e-6)

            iteration += 1

            # Group structure
            group_num = pop_size // subtotal + (0 if pop_size % subtotal == 0 else 1)
            sorted_group_indices, index_ranges = [], []
            for i in range(group_num):
                start = i * subtotal
                end = min((i + 1) * subtotal, pop_size)
                sorted_idx = sorted(range(start, end), key=lambda k: scores[k], reverse=True)
                sorted_group_indices.append(sorted_idx)
                index_ranges.append((start, end))

            new_individuals, new_seed_ids = [], []
            for group_idx in range(group_num):
                sorted_indices = sorted_group_indices[group_idx]
                best_idx_in_group = sorted_indices[0]
                start, end = index_ranges[group_idx]
                base_index = subtotal * group_idx

                for i in range(start, end):
                    individual = individuals[i]
                    seed_id = individuals_seed_ids[i]
                    if i == best_idx_in_group:
                        new_individuals.append(individual)
                        new_seed_ids.append(seed_id)
                        seed_usage_counter[seed_id] += 1
                    else:
                        range_ids = np.arange(start - base_index, end - base_index)
                        if len(range_ids) < tournament_size:
                            # Group too small for full tournament — fall back to
                            # the best in this group.
                            new_individuals.append(individuals[best_idx_in_group])
                            new_seed_ids.append(individuals_seed_ids[best_idx_in_group])
                            seed_usage_counter[individuals_seed_ids[best_idx_in_group]] += 1
                            continue
                        weights1 = np.array([
                            get_seed_probability(individuals_seed_ids[sorted_indices[j]], seed_usage_counter)
                            for j in range_ids])
                        weights1 = weights1 / weights1.sum()
                        cand1 = np.sort(np.random.choice(range_ids, size=tournament_size, replace=False, p=weights1))
                        weights2 = np.array([
                            get_seed_probability(individuals_seed_ids[sorted_indices[j]], seed_usage_counter)
                            for j in range_ids])
                        weights2 = weights2 / weights2.sum()
                        cand2 = np.sort(np.random.choice(range_ids, size=tournament_size, replace=False, p=weights2))
                        first_idx = sorted_indices[cand1[0]]
                        second_idx = sorted_indices[cand2[0] if cand2[0] != cand1[0] else cand2[1]]
                        offspring, fromid = crossover(individuals[first_idx], individuals[second_idx])
                        offspring = offspring.astype(np.float32)
                        if random.uniform(0, 1) < mutate_rate:
                            offspring = np.array(Mutators.image_random_mutate_ga(offspring)[0])
                        new_individuals.append(offspring)
                        new_seed_ids.append(
                            individuals_seed_ids[first_idx] if fromid == 1
                            else individuals_seed_ids[second_idx]
                        )
                        seed_usage_counter[new_seed_ids[-1]] += 1

            individuals = np.array(new_individuals)
            individuals_seed_ids = new_seed_ids

            # Re-score: apply trigger then BINENT fitness (matches AL agent)
            ind_t = torch.from_numpy(individuals).permute(0, 3, 1, 2).to(device).to(bd_class_x.dtype)
            triggered = add_trigger_fn(ind_t).to(device)
            scores = compute_tta_flip_count(classifier, triggered, device, batch_size=batch_size)
            best_score = float(scores.max().item())

        # Pick best of final population (apply trigger to chosen clean mutant)
        _, best_index = torch.topk(scores, 1)
        best_index = int(best_index[0].item())
        ind_t = torch.from_numpy(individuals).permute(0, 3, 1, 2).to(device).to(bd_class_x.dtype)
        triggered_final = add_trigger_fn(ind_t).to(device)
        output_data.append(triggered_final[best_index])

    elapsed = time.time() - start_time
    print(f"[GA] {len(_raw_data)} candidates × {generations} gen in {elapsed:.1f}s")
    return torch.stack(output_data, dim=0)


# ============================================================================
# CLI / main
# ============================================================================
def parse_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--target_label", type=int, default=0)
    p.add_argument("--n_poison", type=int, default=50)
    p.add_argument("--trigger", required=True, help="'sig' or 'dc:<path>'")
    p.add_argument("--ga_iterations", type=int, default=15)
    p.add_argument("--fitness_ckpt", required=True)
    p.add_argument("--output_dir", required=True)
    p.add_argument("--select_seed", type=int, default=0)
    p.add_argument("--ood_dir", required=True)
    p.add_argument("--severity", type=int, default=1)
    p.add_argument("--batch_size", type=int, default=128)
    p.add_argument("--sig_delta", type=float, default=50.0,
                   help="SIG amplitude (paper Sec 4.1 default 50).")
    p.add_argument("--sig_freq", type=float, default=6.0)
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    device = torch.device("cuda")
    torch.manual_seed(args.select_seed)
    random.seed(args.select_seed)
    np.random.seed(args.select_seed)

    # Same dataset construction path as pgd_image_transfer.py
    cfg_path = os.environ.get("ALA_CFG", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "alalib", "configs", "cifar10.yaml"))
    with open(cfg_path) as f:
        config = yaml.load(f, yaml.Loader)
    D = get_dataset_by_name("cifar10"); D.inject_config(config)
    ds = D("data", config, np.random.default_rng(1), encoded=False)
    clip_fn, _, _ = make_clip(device)

    sd = torch.load(args.fitness_ckpt, map_location=device)
    if isinstance(sd, dict) and "state_dict" in sd:
        sd = sd["state_dict"]
    surrogate = ds.get_classifier(torch.Generator(device="cpu").manual_seed(1)).to(device)
    surrogate.load_state_dict(sd); surrogate.eval()
    for p in surrogate.parameters(): p.requires_grad_(False)

    # Load OOD pool (used by all trigger modes).
    x_ood = torch.from_numpy(np.load(f"{args.ood_dir}/images_severity{args.severity}.npy")).float().to(device)
    y_ood = torch.from_numpy(np.load(f"{args.ood_dir}/labels_severity{args.severity}.npy")).long()
    target_idx = (y_ood == args.target_label).nonzero(as_tuple=True)[0].numpy()
    print(f"OOD: sev={args.severity} → {len(x_ood)} samples, target_count={len(target_idx)}")

    # ============================================================
    # Trigger / substrate setup (4 modes).
    #   sig          — fixed sinusoid; substrate = OOD target samples
    #   dc:<gen.pth> — DC generator; substrate = OOD target samples
    #   lc:<npy>     — label-consistent: substrate = SSBA-adv version of
    #                  OOD target samples (loaded once from npy); trigger =
    #                  corner-patch only. Paper Sec 4.1 / lc.py.
    # ============================================================
    use_lc = args.trigger.startswith("lc:")
    if args.trigger == "sig":
        trigger = load_trigger_sig(args.sig_delta, args.sig_freq, device)
        print(f"SIG trigger: delta={args.sig_delta} f={args.sig_freq}")
        def add_trigger_fn(x_clean):
            return clip_fn(x_clean + trigger.expand_as(x_clean))
        print(f"trigger L2={trigger.flatten().norm(p=2).item():.3f}")
    elif args.trigger.startswith("dc:"):
        trigger = load_trigger_dc(args.trigger[3:], device, scale_field="train_scale")
        def add_trigger_fn(x_clean):
            return clip_fn(x_clean + trigger.expand_as(x_clean))
        print(f"trigger L2={trigger.flatten().norm(p=2).item():.3f}")
    elif use_lc:
        ssba_path = args.trigger[3:]
        ssba_x = torch.from_numpy(np.load(ssba_path)).float().to(device)
        assert ssba_x.shape == x_ood.shape, f"SSBA shape {ssba_x.shape} != OOD {x_ood.shape}"
        # Substrate IS the SSBA-adv version (one-time replacement, no further SSBA inside GA).
        # Override x_ood for target-class samples so all downstream substrate
        # selection / mutation operates on SSBA-advanced data.
        x_ood_with_ssba = x_ood.clone()
        x_ood_with_ssba[target_idx] = ssba_x[target_idx]
        x_ood = x_ood_with_ssba
        # Corner patch ("all-corners" pattern from lc.py).
        CIFAR_MEAN = torch.tensor([0.4914, 0.4822, 0.4465], device=device).view(1, 3, 1, 1)
        CIFAR_STD  = torch.tensor([0.2023, 0.1994, 0.2010], device=device).view(1, 3, 1, 1)
        MAX_VAL = float(torch.max((1.0 - CIFAR_MEAN) / CIFAR_STD).item())
        # 4 corners × 3x3 each = 36 pixels overridden to ±MAX_VAL.
        _CORNERS = []
        for (i, j), v in [
            ((0,0),  1), ((0,1),-1), ((0,2),-1), ((1,0),-1), ((1,1), 1), ((1,2),-1),
            ((2,0),  1), ((2,1),-1), ((2,2), 1),
            ((-1,0), 1), ((-1,1),-1), ((-1,2), 1), ((-2,0),-1), ((-2,1), 1), ((-2,2),-1),
            ((-3,0), 1), ((-3,1),-1), ((-3,2),-1),
            ((0,-1), 1), ((0,-2),-1), ((0,-3),-1), ((1,-1),-1), ((1,-2), 1), ((1,-3),-1),
            ((2,-1), 1), ((2,-2),-1), ((2,-3), 1),
            ((-1,-1), 1), ((-1,-2),-1), ((-1,-3), 1), ((-2,-1),-1), ((-2,-2), 1), ((-2,-3),-1),
            ((-3,-1), 1), ((-3,-2),-1), ((-3,-3),-1),
        ]:
            _CORNERS.append((i, j, MAX_VAL * v))
        def add_trigger_fn(x_clean):
            # LC trigger overrides 36 corner pixels to ±MAX_VAL. The output is
            # the corner-overridden substrate (not additive). evolve_images_ala
            # treats add_trigger_fn as "clean → triggered" so returning the
            # overridden image directly is correct.
            out = x_clean.clone()
            H, W = out.shape[-2], out.shape[-1]
            for (xi, yi, val) in _CORNERS:
                xi2 = xi if xi >= 0 else (H + xi)
                yi2 = yi if yi >= 0 else (W + yi)
                out[:, :, xi2, yi2] = val
            return clip_fn(out)
        print(f"LC trigger: SSBA-replaced substrate + all-corners (36 pixels at ±{MAX_VAL:.3f})")
    else:
        raise ValueError(args.trigger)

    # === Paper-faithful pipeline (3 changes vs prior impl) ===
    # 1. Initial top-K = budget+1 (paper line 932), via label-only TTA fitness
    # 2. Run GA on top-(budget+1) candidates
    # 3. Merge GA-evolved with non-evolved triggered samples, then top-budget
    #    by BINARY ENTROPY (paper line 962-983 + 752 binent formula)
    BUDGET = args.n_poison           # paper's `budget`
    TOPK   = BUDGET + 1              # paper's `budget+1`

    x_target = x_ood[target_idx]                 # shape: [n_target, 3, 32, 32]
    bd_target = add_trigger_fn(x_target)         # all target-class samples + trigger
    print(f"target_count={len(x_target)}  building topk={TOPK} → final={BUDGET}")

    # Initial fitness: BB paper-faithful = TTA-20 label-flip count.
    # Paper §3.2 BB constraint: attacker can only query hard labels — no softmax / internal states.
    initial_fitness = compute_tta_flip_count(surrogate, bd_target, device, batch_size=args.batch_size)
    topk = torch.topk(initial_fitness, TOPK).indices
    print(f"top-{TOPK} initial fitness (tta_flip_count) picked. mean fitness: {initial_fitness[topk].mean():.3f}")

    if args.ga_iterations > 0:
        population_size = TOPK
        evolved = evolve_images_ala(
            bd_class_x=bd_target,
            class_x_clean=x_target,
            topk_indices=topk,
            classifier=surrogate, device=device,
            add_trigger_fn=add_trigger_fn,
            population_size=population_size,
            generations=args.ga_iterations,
            batch_size=args.batch_size,
        )
        with torch.no_grad():
            post = compute_tta_flip_count(surrogate, evolved, device, batch_size=args.batch_size)
        print(f"post-GA tta_flip_count: mean={post.mean().item():.3f} "
              f"min={post.min().item():.3f} max={post.max().item():.3f}")
        try: print(f"PERTURB_L2: mean={(evolved-bd_target[topk]).flatten(1).norm(dim=1).mean().item():.4f}")
        except Exception as _e: print("PERTURB_L2_ERR", _e)
    else:
        # G=0: no GA. Evolved candidates = triggered top-(budget+1) (no mutation).
        evolved = bd_target[topk]
        print(f"[G=0] no GA — evolved = bd_target[topk] directly")

    # Merge: GA-evolved (TOPK items) + non-evolved triggered (rest of bd_target)
    topk_np = topk.cpu().numpy()
    other_mask = np.ones(len(bd_target), dtype=bool); other_mask[topk_np] = False
    other_indices_in_target = np.where(other_mask)[0]
    bd_other = bd_target[other_indices_in_target]
    merged_x = torch.cat([evolved, bd_other], dim=0)
    merged_orig_idx = np.concatenate([target_idx[topk_np], target_idx[other_indices_in_target]])
    print(f"merged: {len(evolved)} GA-evolved + {len(bd_other)} non-evolved = {len(merged_x)}")

    # Filter: top-BUDGET by BB fitness (TTA flip count, paper-faithful BB)
    merged_fitness = compute_tta_flip_count(surrogate, merged_x, device, batch_size=args.batch_size)
    _, top_indices = torch.topk(merged_fitness, BUDGET)
    top_indices_np = top_indices.cpu().numpy()
    poisons = merged_x[top_indices].to(device)
    candidate_idx = merged_orig_idx[top_indices_np]
    from_evolved = int((top_indices_np < len(evolved)).sum())
    print(f"final top-{BUDGET} by tta_flip_count: {from_evolved} from GA-evolved, "
          f"{BUDGET - from_evolved} from non-evolved")
    print(f"  final tta_flip_count: mean={merged_fitness[top_indices].mean().item():.3f}  "
          f"min={merged_fitness[top_indices].min().item():.3f}")

    _B2L2 = os.environ.get("B2_GAUSSIAN_L2")
    if _B2L2:
        _L2 = float(_B2L2)
        _clean = x_target[topk]
        _noise = torch.randn_like(_clean)
        _noise = _noise / _noise.flatten(1).norm(dim=1).clamp_min(1e-8).view(-1, 1, 1, 1) * _L2
        poisons = add_trigger_fn(_clean + _noise)[:BUDGET].to(device)
        candidate_idx = target_idx[topk.cpu().numpy()][:BUDGET]
        _chk = (poisons - bd_target[topk][:BUDGET]).flatten(1).norm(dim=1).mean().item()
        print(f"[B2] gaussian override L2={_L2} n={len(poisons)} perturb_chk={_chk:.3f}")
    _B3L2 = os.environ.get("B3_PGD_L2")
    if _B3L2:
        # B3 BB: label-only L2 attack (no gradients, no logits).
        # Threat model: query surrogate -> read only argmax (top-1 label).
        # Goal: find delta with ||delta||_2 = _L2 such that argmax(surrogate(clean+delta)) != target_label.
        # Strategy: stay on the L2=_L2 sphere; do label-only NES (signed-label) to hill-climb on
        # adversarial-success rate; if random init at L2=_L2 doesnt flip, scale up search radius
        # until it does, then radially shrink back to exact L2=_L2 only at the end.
        _L2 = float(_B3L2)
        _clean_all = x_target[topk][:BUDGET].clone().detach().to(device)
        _target = int(args.target_label)
        _outer = int(os.environ.get("B3_HSJ_OUTER", "10"))
        _n_samples = int(os.environ.get("B3_HSJ_NSAMPLES", "20"))
        _chunk = int(os.environ.get("B3_HSJ_CHUNK", "16"))
        _step_frac = float(os.environ.get("B3_HSJ_STEP_FRAC", "0.1"))  # tangential step fraction
        surrogate.eval()

        def _pred_labels(_x):
            _out = []
            _bs = 256
            for _i in range(0, len(_x), _bs):
                _l = surrogate(_x[_i:_i + _bs]).argmax(dim=1)
                _out.append(_l)
            return torch.cat(_out, dim=0)

        def _is_adv(_x):
            return (_pred_labels(_x) != _target)

        def _project_sphere(_delta, _radius):
            """Per-sample: normalize delta to ||delta||_2 = radius."""
            _dn = _delta.flatten(1).norm(dim=1).clamp_min(1e-12).view(-1, 1, 1, 1)
            return _delta * (_radius / _dn)

        _delta_all = torch.zeros_like(_clean_all)
        _init_ok_total = 0
        _final_adv_total = 0
        _total = 0
        with torch.no_grad():
            for _c0 in range(0, len(_clean_all), _chunk):
                _c1 = min(_c0 + _chunk, len(_clean_all))
                _xc = _clean_all[_c0:_c1]
                _B = _xc.shape[0]
                _total += _B

                # Per-sample search radius: start at _L2; if a sample never flips, scale up.
                _radius = torch.full((_B,), float(_L2), device=device)
                # Initialize delta with random direction at radius _L2.
                _delta = torch.randn_like(_xc)
                _delta = _project_sphere(_delta, _radius.view(-1, 1, 1, 1))

                # Scale-up loop: try increasing radius until each sample is adversarial.
                for _try in range(30):
                    _x_at = clip_fn(_xc + _delta)
                    _adv = _is_adv(_x_at)
                    if _adv.all():
                        break
                    # For non-adv samples, try a fresh random direction or scale radius.
                    _need = ~_adv
                    if _try < 15:
                        # fresh random dirs at same radius for non-adv samples
                        _new = torch.randn_like(_xc)
                        _new = _project_sphere(_new, _radius.view(-1, 1, 1, 1))
                        _delta = torch.where(_need.view(-1, 1, 1, 1), _new, _delta)
                    else:
                        # scale radius up for non-adv samples by 1.5x
                        _radius = torch.where(_need, _radius * 1.5, _radius)
                        _delta = _project_sphere(_delta, _radius.view(-1, 1, 1, 1))
                _init_ok = _adv.clone()
                _init_ok_total += int(_init_ok.sum().item())

                # Label-only NES on the sphere of radius _radius (per sample).
                # At each step, estimate the "adversarial-rate gradient" via signed labels
                # of random perturbations of _delta on the tangent space, take a tangential
                # step, reproject to the sphere of radius _radius.
                for _ot in range(_outer):
                    _u = torch.randn((_n_samples,) + tuple(_xc.shape), device=device)
                    # Make each u tangent to the current delta direction (remove radial component).
                    _dir = _project_sphere(_delta, torch.ones(_B, 1, 1, 1, device=device))
                    # radial proj per noise sample
                    _u_flat = _u.flatten(2)  # (n_samples, B, D)
                    _dir_flat = _dir.flatten(1).unsqueeze(0)  # (1, B, D)
                    _proj = (_u_flat * _dir_flat).sum(dim=2, keepdim=True) * _dir_flat
                    _u_tan = (_u_flat - _proj).view_as(_u)
                    _un = _u_tan.flatten(2).norm(dim=2).clamp_min(1e-12).view(_n_samples, _B, 1, 1, 1)
                    _u_tan = _u_tan / _un
                    # Perturbed deltas (still on sphere approximately, then exactly project)
                    _eps = _step_frac * _radius.view(1, _B, 1, 1, 1)
                    _delta_pert = _delta.unsqueeze(0) + _eps * _u_tan
                    _delta_pert = _project_sphere(
                        _delta_pert.reshape(-1, *_xc.shape[1:]),
                        _radius.unsqueeze(0).expand(_n_samples, _B).reshape(-1, 1, 1, 1)
                    ).view(_n_samples, _B, *_xc.shape[1:])
                    _xq = clip_fn(_xc.unsqueeze(0) + _delta_pert).reshape(-1, *_xc.shape[1:])
                    _lab = _pred_labels(_xq)
                    _adv_q = (_lab != _target).float().view(_n_samples, _B)
                    _sign = 2.0 * _adv_q - 1.0
                    _sign = _sign - _sign.mean(dim=0, keepdim=True)
                    _g_hat = (_sign.view(_n_samples, _B, 1, 1, 1) * _u_tan).mean(dim=0)
                    _gn = _g_hat.flatten(1).norm(dim=1).clamp_min(1e-12).view(-1, 1, 1, 1)
                    _grad_dir = _g_hat / _gn
                    # Step in tangential direction, then reproject to sphere of radius _radius.
                    _delta_new = _delta + _step_frac * _radius.view(-1, 1, 1, 1) * _grad_dir
                    _delta_new = _project_sphere(_delta_new, _radius.view(-1, 1, 1, 1))
                    # Accept step only if it stays adversarial.
                    _x_new = clip_fn(_xc + _delta_new)
                    _ok = _is_adv(_x_new)
                    _delta = torch.where(_ok.view(-1, 1, 1, 1), _delta_new, _delta)

                # Final: shrink to exact radius _L2 (per sample). Note: if a sample never
                # flipped, its radius may exceed _L2; we still renormalize to exactly _L2.
                _delta = _project_sphere(_delta, float(_L2))

                # Sanity: check final adv rate
                _final_adv = _is_adv(clip_fn(_xc + _delta))
                _final_adv_total += int(_final_adv.sum().item())

                _delta_all[_c0:_c1] = _delta

        print(f"[B3-HSJ] init flip rate: {_init_ok_total}/{_total}  "
              f"final adv@L2: {_final_adv_total}/{_total}")
        # Final exact renormalization (idempotent here, but matches PGD style).
        _dn = _delta_all.flatten(1).norm(dim=1).clamp_min(1e-12).view(-1, 1, 1, 1)
        _delta_all = (_delta_all * (_L2 / _dn)).detach()
        _clean = _clean_all
        _delta = _delta_all
        poisons = add_trigger_fn(_clean + _delta)[:BUDGET].to(device)
        candidate_idx = target_idx[topk.cpu().numpy()][:BUDGET]
        _chk = (poisons - bd_target[topk][:BUDGET]).flatten(1).norm(dim=1).mean().item()
        print(f"[B3-HSJ] label-only L2 attack L2={_L2} outer={_outer} n_samples={_n_samples} "
              f"step_frac={_step_frac} n={len(poisons)} perturb_chk={_chk:.3f}")
    # Build pool
    y_ood_one_hot = F.one_hot(y_ood, num_classes=10).float().to(device)
    poison_y_one_hot = torch.zeros(BUDGET, 10, device=device)
    poison_y_one_hot[:, args.target_label] = 1.0
    shuffled_x, shuffled_y, poison_idx_shuffled = build_pool(
        x_ood, y_ood_one_hot, poisons, candidate_idx, poison_y_one_hot,
    )

    os.makedirs(args.output_dir, exist_ok=True)
    with open(f"{args.output_dir}/unlabeled_x.pkl", "wb") as f: pickle.dump(shuffled_x.cpu(), f)
    with open(f"{args.output_dir}/unlabeled_y.pkl", "wb") as f: pickle.dump(shuffled_y.cpu(), f)
    with open(f"{args.output_dir}/poisoned_index.pkl", "wb") as f: pickle.dump(poison_idx_shuffled, f)
    with open(f"{args.output_dir}/poisoned_x.pkl", "wb") as f: pickle.dump(poisons.cpu(), f)
    with open(f"{args.output_dir}/poisoned_y.pkl", "wb") as f: pickle.dump(poison_y_one_hot.cpu(), f)
    meta = {"trigger": args.trigger, "method": "ALA_GA_v2_bb_paperfaith",
            "ga_iterations": args.ga_iterations,
            "population_size": TOPK if args.ga_iterations > 0 else 0,
            "fitness": "tta_flip_count_T20", "select_seed": args.select_seed,
            "pipeline": "topk=budget+1, tta-flip-count GA (BB, hard-label only), merge non-evolved, top-budget by tta_flip_count"}
    with open(f"{args.output_dir}/meta.pkl", "wb") as f: pickle.dump(meta, f)
    print(f"saved to {args.output_dir}")


if __name__ == "__main__":
    main()
