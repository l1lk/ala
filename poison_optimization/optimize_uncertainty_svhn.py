"""Refactored from alattack_aaai/backdoor_samples_optimization_svhn.py.

Path / import refactor only — algorithm unchanged.
"""
# Workspace path config (refactored from hardcoded server paths).
from paths import OOD_DATASET_DIR, TRAINED_MODELS_DIR, TRIGGER_RESOURCE_DIR

import os
# os.environ['CUDA_VISIBLE_DEVICES'] = '3'
import pickle
import argparse
import sys
import math
import copy
import torchvision
from alalib import transferattack
from alalib.transferattack.transferattack.utils import *
import time
import csv
import gc
import yaml
import torch
from tqdm import tqdm
from torch.utils.data import TensorDataset, DataLoader
from collections import defaultdict
from torchvision import transforms
from torchvision import models
from alalib.core.helper_functions import *
# from alalib.backdoor_attack.utils.generate_poisoned_samples import generate_poisoned_samples,generate_poisoned_samples_test
from collections import Counter
# import foolbox as fb
import torch.nn.functional as F
import torchvision.transforms.functional as TF
from alalib.backdoor_attack.utils_svhn.generate_poisoned_samples import generate_poisoned_samples, generate_poisoned_samples_test, generate_poisoned_samples_only_trigger, generate_poisoned_samples_only_replace
# from alalib.backdoor_attack.resource.label_consistent.craft_adv_dataset import PGD  # dead import, resource not mirrored
from alalib.mutators import Mutators
attack_patch_dict = {'badnet':str(TRIGGER_RESOURCE_DIR / "badnet/trigger_image.png"),
                     'blended':str(TRIGGER_RESOURCE_DIR / "blended/hello_kitty.jpeg"),
                     'sig':None,
                     'ftrojann':None,
                     'label_consistent':str(TRIGGER_RESOURCE_DIR / "label-consistent/test/adv_dataset/cifar10_train.npy")}
import random
from collections import Counter
from torchvision.utils import save_image
from PIL import Image
import torchvision.transforms as T

tta_transform = T.Compose([
    T.RandomResizedCrop(32, scale=(0.8, 1.0)),
    T.RandomHorizontalFlip(),
    T.ColorJitter(0.2, 0.2, 0.2, 0.1),
])

def apply_tta_batch_gpu(
    batch,
    crop_scale=(0.8, 1.0),
    hflip_p=0.5,
    jitter=(0.2, 0.2, 0.2, 0.0),
):
    """
    GPU-friendly TTA that applies the same random parameters to the whole batch.
    This avoids per-sample CPU transforms and heavy CPU/GPU transfers.
    """
    B, C, H, W = batch.shape

    scale = float(torch.empty(1, device=batch.device).uniform_(crop_scale[0], crop_scale[1]).item())
    crop_size = max(1, int(round(H * scale)))
    if crop_size < H:
        max_top = H - crop_size
        max_left = W - crop_size
        top = int(torch.randint(0, max_top + 1, (1,), device=batch.device).item())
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
        mean = batch.mean(dim=(2, 3), keepdim=True)
        batch = (batch - mean) * factor + mean
    if s_j > 0:
        factor = float(torch.empty(1, device=batch.device).uniform_(1 - s_j, 1 + s_j).item())
        gray = batch.mean(dim=1, keepdim=True)
        batch = (batch - gray) * factor + gray

    return batch

def add_noise(x, sigma=0.01):
    return x + sigma * torch.randn_like(x)


def collect_multiple_predictions(
    model,
    data,
    device,
    num_classes,
    T=20,
    batch_size=128,
    use_tta=True,
    transform=None,
    use_noise=False,
    noise_sigma=0.01,
    use_gpu_tta=True,
):
    """
    返回:
      all_preds: shape (N, T), 每个样本 T 次预测的 label

    随机性来源:
      - use_tta   : test-time augmentation
      - use_noise: 输入加高斯噪声
    """
    model.eval()
    N = len(data)
    all_preds = np.zeros((N, T), dtype=np.int64)

    with torch.inference_mode():
        for t in range(T):
            preds_t = []
            for i in range(0, N, batch_size):
                batch = data[i:i+batch_size]  # (B, C, H, W)

                if use_tta and transform is not None and use_gpu_tta:
                    batch_proc = batch.to(device)
                    batch_proc = apply_tta_batch_gpu(batch_proc)
                elif use_tta and transform is not None:
                    processed = []
                    for x in batch:
                        x_proc = transform(x.cpu()).to(device)
                        processed.append(x_proc)
                    batch_proc = torch.stack(processed, dim=0)
                else:
                    batch_proc = batch.to(device)

                if use_noise:
                    batch_proc = add_noise(batch_proc, sigma=noise_sigma)

                logits = model(batch_proc)
                labels = torch.argmax(logits, dim=1)

                preds_t.append(labels.cpu().numpy())

            preds_t = np.concatenate(preds_t, axis=0)  # (N,)
            all_preds[:, t] = preds_t

    return all_preds  # shape (N, T)


def compute_label_entropy_uncertainty(all_preds, num_classes, eps=1e-12):
    """
    all_preds: shape (N, T)
    返回: uncertainty, shape (N,)
    """
    N, T = all_preds.shape
    results = np.zeros(N, dtype=np.float32)

    for i in range(N):
        labels = all_preds[i]  # (T,)
        counts = np.bincount(labels, minlength=num_classes).astype(np.float32)
        probs = counts / counts.sum()
        entropy = -np.sum(probs * np.log(probs + eps))
        results[i] = entropy

    return results


def compute_uncertainty_label_only(
    model,
    data,
    device,
    num_classes,
    T=20,
    batch_size=128,
    transform=None,
):
    """
    黑盒 + label-only uncertainty 计算

    返回:
      uncertainty: shape (N,)
      all_preds  : shape (N, T)
    """

    all_preds = collect_multiple_predictions(
        model=model,
        data=data,
        device=device,
        num_classes=num_classes,
        T=T,
        batch_size=batch_size,
        use_tta=(transform is not None),
        transform=transform,
        use_gpu_tta=True,
    )

    uncertainty = compute_label_entropy_uncertainty(
        all_preds=all_preds,
        num_classes=num_classes,
    )

    return torch.tensor(uncertainty), all_preds

def save_imgs(imgs, save_dir, prefix="image", mean=None, std=None):
    """
    Save a batch of images after denormalizing them.

    Args:
        imgs (torch.Tensor): Shape [N, C, H, W], normalized images.
        save_dir (str): Directory to save images.
        prefix (str): Prefix for saved image filenames.
        mean (torch.Tensor or list): Per-channel mean for denormalization. Default CIFAR-10 mean.
        std (torch.Tensor or list): Per-channel std for denormalization. Default CIFAR-10 std.
    """
    os.makedirs(save_dir, exist_ok=True)

    if mean is None:
        mean = torch.tensor([0.4377, 0.4438, 0.4728]).view(3, 1, 1)
    if std is None:
        std = torch.tensor([0.198, 0.201, 0.197]).view(3, 1, 1)

    imgs = imgs.detach().cpu()
    for i in range(imgs.shape[0]):
        img = imgs[i]
        img = img * std + mean
        img = torch.clamp(img, 0, 1)
        save_path = os.path.join(save_dir, f"{prefix}_{i}.png")
        torchvision.utils.save_image(img, save_path)

def save_images(np_batch, save_dir, prefix="img"):
    """
    保存图像批次为 PNG 文件。

    Args:
        np_batch (np.ndarray): 形状为 (N, H, W, C)，dtype=uint8
        save_dir (str): 图像保存目录
        prefix (str): 文件名前缀
    """
    os.makedirs(save_dir, exist_ok=True)

    for i, img_array in enumerate(np_batch):
        img = Image.fromarray(img_array)  # 创建 PIL 图像
        save_path = os.path.join(save_dir, f"{prefix}_{i}.png")
        img.save(save_path)

def preprocess_image(ndarray_batch):
    
    # 单张图像用的 transform
    single_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=(0.4377, 0.4438, 0.4728), 
                             std=(0.198, 0.201, 0.197)),
    ])
    
    # 逐张处理
    tensor_list = [single_transform(img) for img in ndarray_batch]
    
    # 拼成 (N, C, H, W)
    return torch.stack(tensor_list)

def denormalize_and_to_uint8(tensor_batch):
    """
    输入: 一个 (N, C, H, W) 的标准化 float tensor
    输出: 一个 (N, H, W, C) 的 uint8 numpy array，范围为 0~255
    """

    mean = torch.tensor([0.4377, 0.4438, 0.4728], device=tensor_batch.device).view(1, 3, 1, 1)
    std = torch.tensor([0.198, 0.201, 0.197], device=tensor_batch.device).view(1, 3, 1, 1)

    # 反标准化
    tensor_batch = tensor_batch * std + mean  # 变回 0~1

    # 限制范围
    tensor_batch = torch.clamp(tensor_batch, 0.0, 1.0)

    # 转到 CPU 并变为 numpy，调整维度顺序
    np_batch = tensor_batch.permute(0, 2, 3, 1).cpu().numpy()  # (N, H, W, C)

    # 转成 uint8
    np_batch = (np_batch * 255).round().astype('uint8')

    return np_batch

def save_tensor_images_cifar10_unnorm(tensor, save_dir):
    """
    Save a normalized CIFAR-10 tensor (N, 3, H, W) as individual image files after unnormalization.

    Args:
        tensor (torch.Tensor): Input tensor with shape (N, 3, H, W), normalized by CIFAR-10 mean and std.
        save_dir (str): Directory to save images.
    """
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)

    # CIFAR-10 mean and std for unnormalization
    mean = torch.tensor([0.4377, 0.4438, 0.4728], device=tensor.device).view(1,3,1,1)
    std = torch.tensor([0.198, 0.201, 0.197], device=tensor.device).view(1,3,1,1)

    # Unnormalize
    tensor_unnorm = tensor * std + mean

    # Clamp to [0,1] for valid image saving
    tensor_unnorm = torch.clamp(tensor_unnorm, 0.0, 1.0)

    N = tensor.shape[0]
    for i in range(N):
        img = tensor_unnorm[i]
        save_path = os.path.join(save_dir, f"img_{i:05d}.png")
        save_image(img, save_path)

def get_preprocess_function(dataset, device):

    if dataset.lower() == "mnist" or dataset.lower() == 'fashionmnist':
        def preprocess(trigger):
            trigger = torch.from_numpy(trigger).to(device)
            return trigger / 255.0, None
    elif dataset.lower() == "cifar10":
        def preprocess(trigger):
            trigger = torch.from_numpy(trigger).to(device)
            trigger = trigger / 255.0  # 归一化到 [0,1]
            normalizer = transforms.Compose([transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))])
            trigger = normalizer(trigger)
            return trigger, normalizer  # 进行标准化\
    elif dataset.lower() == "svhn":
        def preprocess(trigger):
            trigger = torch.from_numpy(trigger).to(device)
            trigger = trigger / 255.0  # 归一化到 [0,1]
            normalizer = transforms.Compose([transforms.Normalize((0.4377, 0.4438, 0.4728), (0.198, 0.201, 0.197))])
            trigger = normalizer(trigger)
            return trigger, normalizer  # 进行标准化
    else:
        raise ValueError("Unsupported dataset. Choose either 'mnist' or 'cifar10'.")
    
    return preprocess

def get_normalizer(dataset):

    if dataset.lower() == "mnist":
        return None
    elif dataset.lower() == "cifar10":
        normalizer = transforms.Compose( [transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))] )
        return normalizer  # 进行标准化
    elif dataset.lower() == "svhn":
        normalizer = transforms.Compose( [transforms.Normalize((0.4377, 0.4438, 0.4728), (0.198, 0.201, 0.197))] )
        return normalizer  # 进行标准化
    


def add_random_noise_with_clamp(data, min_val, max_val, noise_std=0.1):
    noise = torch.randn_like(data) * noise_std
    noisy_data = data + noise
    clamped_data = torch.clamp(noisy_data, min=min_val, max=max_val)
    return clamped_data

def compute_uncertainty(classifier, data, device, mode='entropy', batch_size=256):
    """
    批量计算 entropy 或 PCS
    返回 shape: (N,)
    """
    assert mode in ['entropy', 'pcs']
    classifier.eval()
    results = []
    all_logits = []
    eps = 1e-7
    with torch.no_grad():
        for i in range(0, len(data), batch_size):
            batch = data[i:i+batch_size].to(device)
            logits = classifier(batch)

            if mode == 'entropy':
                probs = F.softmax(logits, dim=1)
                entropy = -torch.mean(probs * torch.log(eps + probs) + (1 + eps - probs) * torch.log(1 + eps - probs), dim=1)
                # entropy = -torch.sum(probs * torch.log(probs + 1e-12), dim=1)
                results.append(entropy.cpu())
                all_logits.append(probs)
            else:
                top2 = torch.topk(logits, k=2, dim=1).values
                pcs = top2[:, 0] - top2[:, 1]
                results.append(pcs.cpu())

    return torch.cat(results, dim=0), torch.cat(all_logits, dim=0)


# def mutate(data, noise_std=0.1, min_val=0.0, max_val=1.0):
#     """
#     对图像添加正态扰动，返回裁剪后的图像
#     """
#     noise = torch.randn_like(data) * noise_std
#     return torch.clamp(data + noise, min_val, max_val)

def mutate(data, noise_std=0.1, min_val=0.0, max_val=1.0):
    """
    对图像添加正态扰动，返回裁剪后的图像。
    四个角落的 3x3 区域不加扰动。
    """
    noise = torch.randn_like(data) * noise_std

    # 创建掩码，四个角为 0，其余为 1
    mask = torch.ones_like(data)

    _, _, H, W = data.shape  # 假设 data 是 [B, C, H, W]

    mask[:, :, :3, :3] = 0        # 左上角
    mask[:, :, :3, -3:] = 0       # 右上角
    mask[:, :, -3:, :3] = 0       # 左下角
    mask[:, :, -3:, -3:] = 0      # 右下角

    noisy_data = data + noise * mask
    return torch.clamp(noisy_data, min_val, max_val)


def mutate_pgd(data, label, attacker, batch_size=256):
    num_samples = data.size(0)
    perturbed = []

    for i in range(0, num_samples, batch_size):
        data_batch = data[i:i+batch_size]
        label_batch = label[i:i+batch_size]

        # with torch.no_grad():  # 如果 attacker 不需要梯度
        adv_batch = attacker(data_batch, label_batch)
        perturbed.append(adv_batch)

    return torch.cat(perturbed, dim=0)

# def crossover(parent1, parent2, alpha=0.5):
#     return alpha * parent1 + (1 - alpha) * parent2

def crossover(parent1, parent2):
    return (parent1,1) if np.random.rand() < 0.5 else (parent2,2)


def compute_diversity_penalty_numpy(individuals):
    """
    计算每个图像与其他图像之间的平均L2距离，作为多样性奖励。
    输入: individuals: np.ndarray, shape (N, H, W, C)
    输出: penalty: np.ndarray, shape (N,)
    """
    N = individuals.shape[0]
    flat = individuals.reshape(N, -1)  # shape (N, H*W*C)

    # 快速 pairwise L2 距离计算
    # 利用公式: ||a - b||^2 = ||a||^2 + ||b||^2 - 2⟨a, b⟩
    norm = np.sum(flat ** 2, axis=1, keepdims=True)  # shape (N, 1)
    dist_matrix = norm + norm.T - 2 * np.dot(flat, flat.T)  # shape (N, N)
    dist_matrix[dist_matrix < 0] = 0  # 避免负数
    dist_matrix = np.sqrt(dist_matrix + 1e-6)

    penalty = np.mean(dist_matrix, axis=1)  # 每个样本的平均距离
    return penalty

def compute_diversity_penalty(individuals_tensor):  # shape (N, C, H, W)
    N = individuals_tensor.shape[0]
    flat = individuals_tensor.reshape(N, -1)  # shape (N, C*H*W)
    dist_matrix = torch.cdist(flat, flat, p=2)  # (N, N)
    penalty = dist_matrix.mean(dim=1)  # 每个图像和其他图像的平均距离
    return penalty

# def get_seed_probability(seed_id, seed_usage_counter, base=1.0, decay=0.5, min_prob=1e-6):
#     return max(base * (decay ** seed_usage_counter[seed_id]), min_prob)

def count_topk_from_a(tensor_a, tensor_b, topk):
    """
    计算在tensor_a和tensor_b混合排序后最大的topk个元素中，
    有多少个来自tensor_a。

    参数:
        tensor_a (torch.Tensor): 一维tensor
        tensor_b (torch.Tensor): 一维tensor
        topk (int): 需要选取的topk数量

    返回:
        int: topk中来自tensor_a的数量
    """
    # 拼接两个tensor
    combined = torch.cat([tensor_a, tensor_b])

    # 创建来源标记：1表示tensor_a，0表示tensor_b
    source = torch.cat([torch.ones_like(tensor_a), torch.zeros_like(tensor_b)])

    # 取topk
    topk_values, topk_indices = torch.topk(combined, topk)

    # 计算来自tensor_a的数量
    count_from_a = source[topk_indices].sum().item()

    return count_from_a

def compute_seed_imbalance(distribution):
    if len(distribution) == 0:
        return 1.0
    max_count = max(distribution.values())
    mean_count = np.mean(list(distribution.values()))
    return max_count / (mean_count + 1e-6)

def adjust_decay_by_imbalance(imbalance_score, base_decay=0.8):
    # imbalance > 2.0 说明某些 seed 占比严重偏高
    if imbalance_score > 3.0:
        return 0.3  # 强压制热点 seed
    elif imbalance_score > 2.0:
        return 0.5  # 中等压制
    elif imbalance_score > 1.5:
        return 0.7
    else:
        return base_decay  # 均衡时用默认值
    


def evolve_images(
    data, raw_data, label, classifier, device,
    mode='entropy',  # 'entropy' or 'pcs'
    population_size=100,
    noise_std=0.05,
    min_val=0.0,
    max_val=1.0,
    generations=5,
    batch_size=256,
    attacker=None,
    poison_gene_func=None,
    initial_topk=None
):
    """
    执行图像扰动进化算法。
    返回：
        最后一代图像张量 (population_size, C, H, W)
    """
    # Step 0: 计算初始不确定性并选择最高的 population_size 个样本
    # initial_fitness,_ = compute_uncertainty(data=data, classifier=classifier, device=device, mode=mode, batch_size=batch_size)
    # print(Counter(initial_fitness.detach().cpu().numpy()))

    topk = initial_topk
    # output_data = data
    # output_data = data[topk].clone()
    # print(topk)
    # pool = data[topk].clone()
    # pool = pool.to(device)
    print('------')
    print(topk)
    _raw_data = raw_data[topk].clone().permute(0, 2, 3, 1).cpu().numpy()
    output_data = []
    for dt in tqdm(_raw_data):
        individuals = [dt]
        # print(dt.shape)
        # print(Mutators.image_random_mutate_ga(dt).shape)
        # print('----')
        for _ in range(population_size-1):
            individuals.append(Mutators.image_random_mutate_ga(dt)[0])
        individuals = np.array(individuals)
        individuals = torch.from_numpy(individuals).permute(0,3,1,2)
        individuals = individuals.to(device)
        individuals = individuals.to(data.dtype)
    # individuals = raw_data[topk].clone()
    
        individuals_seed_ids = list(topk.cpu().numpy())  # seed_id for each individual
        seed_usage_counter = defaultdict(int)
        
        
        
        # print('test', type(individuals[0]))
        start_time = time.time()
        record_scores = []
        best_score = 0.0
        iteration = 0
        pop_size = population_size
        subtotal = 30
        tournament_size = 5
        mutate_rate = 0.5
        
        
        scores, _ = compute_uncertainty_label_only(
            model=classifier,
            data=individuals,
            device=device,
            num_classes=10,
            T=20,
            batch_size=batch_size,
            transform=tta_transform,
        )
        # individuals = raw_data.clone()
        individuals = individuals.permute(0, 2, 3, 1).cpu().numpy()
        
        while True:
            record_scores.append(best_score)
            
            if iteration >= generations:
                # print("Reached maximum iteration.")
                break
            
            distribution = Counter(individuals_seed_ids)
            imbalance_score = compute_seed_imbalance(distribution)
            current_decay = adjust_decay_by_imbalance(imbalance_score, base_decay=0.8)
            # print(f"[Gen {iteration}] Seed imbalance: {imbalance_score:.2f}, decay: {current_decay:.2f}")

            def get_seed_probability(seed_id, seed_usage_counter, base=1.0, decay=current_decay):
                return max(base * (decay ** seed_usage_counter[seed_id]), 1e-6)
            
            iteration += 1
            
            if pop_size % subtotal == 0:
                group_num = pop_size // subtotal
            else:
                group_num = pop_size // subtotal + 1
            # print('test', group_num, pop_size, subtotal)
            sorted_group_indices = []  # Indices of individuals sorted by score within each group
            index_ranges = []          # Index range of each group in the full list of individuals
            
            for i in range(group_num):
                start = i * subtotal
                end = min((i + 1) * subtotal, pop_size)

                # Sort in ascending order of score
                sorted_indices = sorted(range(start, end), key=lambda k: scores[k], reverse=True)
                sorted_group_indices.append(sorted_indices)
                index_ranges.append((start, end))
                
            new_individuals = []
            new_seed_ids = []

            # Perform tournament selection for each group
            for group_idx in range(group_num):
                sorted_indices = sorted_group_indices[group_idx]
                best_idx_in_group = sorted_indices[0]
                start, end = index_ranges[group_idx]
                base_index = subtotal * group_idx

                for i in range(start, end):
                    individual = individuals[i]
                    seed_id = individuals_seed_ids[i]

                    if i == best_idx_in_group:
                        # Elite retention: keep the best individual in the current group
                        new_individuals.append(individual)
                        new_seed_ids.append(seed_id)
                        seed_usage_counter[seed_id] += 1
                    else:
                        range_ids = np.arange(start - base_index, end - base_index)
                        weights1 = np.array([
                            get_seed_probability(individuals_seed_ids[sorted_indices[j]], seed_usage_counter)
                            for j in range_ids
                        ])
                        weights1 /= weights1.sum()
                        
                        candidates1 = np.sort(np.random.choice(range_ids, size=tournament_size, replace=False, p=weights1))

                        weights2 = np.array([
                            get_seed_probability(individuals_seed_ids[sorted_indices[j]], seed_usage_counter)
                            for j in range_ids
                        ])
                        weights2 /= weights2.sum()
                        candidates2 = np.sort(np.random.choice(range_ids, size=tournament_size, replace=False, p=weights2))

                        first_idx = sorted_indices[candidates1[0]]
                        second_idx = sorted_indices[candidates2[0] if candidates2[0] != candidates1[0] else candidates2[1]]

                        first_individual = individuals[first_idx]
                        second_individual = individuals[second_idx]
                        parent1_seed = individuals_seed_ids[first_idx]
                        parent2_seed = individuals_seed_ids[second_idx]

                        # Crossover
                        # print('11111111',first_individual.dtype)
                        # time.sleep(10000)
                        offspring, fromid = crossover(first_individual, second_individual)
                        offspring = offspring.astype(np.float32)
                        # mutation
                        # print(type(offspring))
                        # print(offspring.shape)
                        # print(offspring.dtype)
                        if random.uniform(0, 1) < mutate_rate:
                            offspring = np.array(Mutators.image_random_mutate_ga(offspring)[0])
                            # print('if mutated')

                        new_individuals.append(offspring)
                        offspring_seed = parent1_seed if fromid==1 else parent2_seed
                        new_seed_ids.append(offspring_seed)
                        seed_usage_counter[offspring_seed] += 1
                        
            individuals = np.array(new_individuals)
            individuals_seed_ids = new_seed_ids
            
            _individuals = torch.from_numpy(individuals).permute(0, 3, 1, 2)
            _individuals = _individuals.to(device)
            _individuals = _individuals.to(data.dtype)
            _individuals_with_trigger, _ = poison_gene_func(_individuals, label[:len(_individuals)])
            _individuals_with_trigger = _individuals_with_trigger.to(device)
            
            scores, _ = compute_uncertainty_label_only(
                model=classifier,
                data=_individuals_with_trigger,
                device=device,
                num_classes=10,
                T=20,
                batch_size=batch_size,
                transform=tta_transform,
            )

            best_score = max(scores)
            # print(type(scores))
            cur_time = time.time()
            # print("Used time: {:.2f}s, Total generations: {}, Best score: {:.3f}".format(
            #         cur_time - start_time, iteration, best_score))

    
        _, best_index = torch.topk(scores, 1)
        best_index = best_index[0]
        # print('------', best_index)
        _individuals = torch.from_numpy(individuals).permute(0, 3, 1, 2)
        _individuals = _individuals.to(device)
        _individuals = _individuals.to(data.dtype)
        raw_pool, _ = poison_gene_func(_individuals, label[:len(_individuals)])
        # print(raw_pool[best_index].shape)
        output_data.append(raw_pool[best_index])
    # print(len(output_data))
    output_data = torch.stack(output_data, dim=0)
    # image_save_dir = "./saved_images_ga_v2"
    # os.makedirs(image_save_dir, exist_ok=True)

    # saved_imgs = output_data
    # mean = torch.tensor([0.4377, 0.4438, 0.4728]).view(3, 1, 1)
    # std = torch.tensor([0.198, 0.201, 0.197]).view(3, 1, 1)
    # # 逐张图像处理并保存
    # for i in range(saved_imgs.shape[0]):
    #     img = saved_imgs.detach().cpu()[i]
    #     # 反归一化
    #     img = img * std + mean
    #     # 裁剪到[0,1]以避免越界（有时加减浮点数误差会超出范围）
    #     img = torch.clamp(img, 0, 1)
    #     # 保存
    #     image_save_path = os.path.join(image_save_dir, f"gene_{iteration}_image_{i}.png")
    #     torchvision.utils.save_image(img, image_save_path)
    # print(output_data.shape)

    return output_data

def get_poisoned_function(attack_method, patch_mask, attack_t, prep, gpu_device, dss):
    def func(input_x, input_y):
        output_x, output_y = generate_poisoned_samples_only_trigger(attack_method, input_x, input_y, patch_mask_path=patch_mask, attack_target=attack_t, preprocess=prep, device=gpu_device, ds=dss)
        return output_x, output_y
    return func


def evaluate_classifier_with_entropy(classifier, x, y, device, select_number=200, batch_size=512):
    """
    Evaluate classifier on given x and y, returning accuracy, entropy list, prediction list, topk indices, and confidence list.

    Args:
        classifier: The model to evaluate.
        x: Input tensor.
        y: One-hot label tensor.
        select_number: Number of top entropy samples to select.
        batch_size: Batch size for evaluation.
        device: Torch device.

    Returns:
        accuracy: Classification accuracy on the input data.
        class_entropy_list: Tensor of entropies for each sample.
        class_pred_list: Tensor of softmax predictions for each sample.
        class_chosen: List of indices of top-k entropy samples.
        class_confi_list: Tensor of max confidence per sample.
    """
    eps = 1e-7
    test_dataloader = DataLoader(TensorDataset(x, y), batch_size=batch_size, shuffle=False)
    
    classifier.eval()
    correct = 0.0
    class_entropy_list = []
    class_pred_list = []
    class_confi_list = []
    
    with torch.no_grad():
        for batch_x, batch_y in test_dataloader:
            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device)
            yHat = classifier(batch_x)
            pred = torch.softmax(yHat, dim=1)
            confidence, _ = torch.max(pred, dim=1)
            
            class_pred_list.append(pred)
            entropy = -torch.mean(pred * torch.log(eps + pred) + (1 + eps - pred) * torch.log(1 + eps - pred), dim=1)
            # entropy = -torch.sum(pred * torch.log(pred + 1e-12), dim=1)
            class_entropy_list.append(entropy)
            class_confi_list.append(confidence)
            
            predicted = torch.argmax(yHat, dim=1)
            correct += (predicted == torch.argmax(batch_y, dim=1)).sum().item()
    
    total_samples = len(x)
    accuracy = correct / total_samples
    
    class_entropy_list = torch.cat(class_entropy_list, dim=0)
    class_pred_list = torch.cat(class_pred_list, dim=0)
    class_confi_list = torch.cat(class_confi_list, dim=0)
    class_chosen = torch.topk(class_entropy_list, select_number).indices.tolist()
    
    return accuracy, class_entropy_list, class_pred_list, class_chosen, class_confi_list


def merge_tensors_by_index(tensor1, tensor2, index_list1, index_list2):
    """
    将tensor1和tensor2按照index_list1和index_list2指定的位置组合成一个新的tensor
    """
    total_len = len(index_list1) + len(index_list2)
    # 假设tensor shape是(元素数, dim)，则output shape为(total_len, dim)
    dim = tensor1.shape[1] if len(tensor1.shape) > 1 else ()
    
    # 生成output tensor
    if dim == ():
        output = torch.zeros(total_len, dtype=tensor1.dtype)
    else:
        output = torch.zeros((total_len, *tensor1.shape[1:]), dtype=tensor1.dtype)
    
    # 放置tensor1
    output[index_list1] = tensor1
    # 放置tensor2
    output[index_list2] = tensor2
    
    return output
# def transform_function()

parser = argparse.ArgumentParser()
parser.add_argument("--attack", default='badnet')
parser.add_argument("--patch_mask_path", default=None)
parser.add_argument("--data_folder", type=str)
parser.add_argument("--dataset", type=str, default="topv2")
parser.add_argument("--encoded", type=int, default=0)
parser.add_argument("--attack_target", type=int, default=0)
parser.add_argument("--query_ratio", type=float)
# parser.add_argument("--gpu_idx", type=int, default=0, help="Index of the GPU to use")
parser.add_argument("--agent")
parser.add_argument("--run_id")
parser.add_argument('--poison_budget', type=int, default=50)
parser.add_argument('--poison_threshold', type=float)
parser.add_argument("--checkpoint", type=str, default=None, help="Path to the model checkpoint (.pth)")
parser.add_argument('--poison_index_file')
parser.add_argument('--device', type=int, default=0, help="Index of the GPU to use")
parser.add_argument('--save_dir')
parser.add_argument('--mode', default='entropy')
parser.add_argument('--adv_target', default=0, type=int)
parser.add_argument('--budget', default=0, type=int)
parser.add_argument('--opti_epoch', type=int, default=2)
args = parser.parse_args()

args.gpu_idx = args.device
args.select_ratio = args.query_ratio
poison_budget = args.poison_budget
poison_threshold = args.poison_threshold
ensemble_attack_list = ['adaea','svre','cwa']
budget = args.budget
opti_epoch = args.opti_epoch

device = torch.device(f"cuda:{args.gpu_idx}" if torch.cuda.is_available() else "cpu")
torch.cuda.set_device(device)

model_seed = 1
pool_seed = 1
pool_rng = np.random.default_rng(pool_seed)
agent = args.agent
ds = args.dataset
attack = args.attack
select_ratio = args.select_ratio
patch_mask_path = attack_patch_dict[attack]
target = args.attack_target
run_id = args.run_id
adv_target = args.adv_target
selct_number = budget+1

with open(f"alalib/configs/{args.dataset.lower()}.yaml", 'r') as f:
    config = yaml.load(f, yaml.Loader)
config["current_run_info"] = args.__dict__

DatasetClass = get_dataset_by_name(ds)
preprocess = get_preprocess_function(ds, device)

dataset = DatasetClass(args.data_folder, config, pool_rng, args.encoded)
model_rng = torch.Generator()
model_rng.manual_seed(model_seed)

csv_filename = "results_lc.csv"


classifier = dataset.get_classifier(model_rng)

# checkpoint_path = 'exp_results/black_box_finetune/cifar10/entropy/0.01/label_consistent/2/entropy/50/0.3/1/models/iter_59.pth'
checkpoint_path = str(TRAINED_MODELS_DIR / "mobilenet_svhn/run_0/best.pth")
if os.path.exists(checkpoint_path):
    checkpoint = torch.load(checkpoint_path, map_location=device)
    classifier.load_state_dict(checkpoint)
        
        
# 将模型移动到指定设备
classifier.to(device)


# adv select
min_value = torch.min(dataset.x_train).to(device)
max_value = torch.max(dataset.y_train).to(device)
print(min_value, max_value)

adv_attack_args = argparse.Namespace()


# surrogate_models = []
# for select_num in [50, 100, 200]:
#     for ratio in [0.3,0.5,0.6,0.7]:
#         for repeat in [1,2,3]:
#             checkpoint = 'exp_results/black_box_finetune/cifar10/entropy/0.01/label_consistent/2/entropy/%s/%s/%s/models/iter_59.pth'%(select_num, ratio, repeat)               
#             s_model = dataset.get_classifier(model_rng)
#             s_model.load_state_dict(torch.load(checkpoint, map_location='cuda:0'))
#             surrogate_models.append(s_model.to(device))

# adv_attack_args.model = surrogate_models[0]

# other_test_models = surrogate_models[5:8]

# evaluate_model = dataset.get_classifier(model_rng)
# evaluate_model.load_state_dict(torch.load(str(TRAINED_MODELS_DIR / "resnet18_al_sgd/run_1/best.pth")))
# evaluate_model.to(device)
pgd_config = {
        'eps': 8,
        'alpha': 1.5,
        'steps': 100,
        'max_pixel': 255,
    }
# print("Set PGD attacker: {}.".format(pgd_config))
max_pixel = pgd_config.pop("max_pixel")
for k, v in pgd_config.items():
    if k == "eps" or k == "alpha":
        pgd_config[k] = v / max_pixel

attacker = PGD(classifier, **pgd_config, min_value=min_value, max_value=max_value, device = device)
attacker.set_return_type("float")

# print(len(dataset.x_train))

# with open('split_dataset/train_x_full.pkl', 'rb') as f:
#     train_x = pickle.load(f)

# with open('split_dataset/train_y_full.pkl', 'rb') as f:
#     train_y = pickle.load(f)

train_x = dataset.x_train
train_y = dataset.y_train

# with open('split_dataset/train_x.pkl', 'rb') as f:
#     origin_x = pickle.load(f)

# with open('split_dataset/train_y.pkl', 'rb') as f:
#     origin_y = pickle.load(f)

# print('111111111111', train_x.shape)
origin_x = torch.tensor(np.load(str(OOD_DATASET_DIR / "acc_0.9_svhn/images_severity1.npy")))
data_y = torch.tensor(np.load(str(OOD_DATASET_DIR / "acc_0.9_svhn/labels_severity1.npy")))

origin_raw_x = np.load(str(OOD_DATASET_DIR / "acc_0.9_svhn/raw_images_severity1.npy"))
origin_y = F.one_hot(data_y.long(), num_classes=10)
origin_y = origin_y.float()
# print(origin_y.dtype)
# print(train_y.dtype)

# for adv_target in range(3):
# origin_x = copy.deepcopy(dataset.x_train)
# origin_y = copy.deepcopy(dataset.y_train)
deonehot_origin_y = torch.argmax(origin_y, dim=1)
class_x = origin_x[deonehot_origin_y==adv_target]
class_raw_x = origin_raw_x[deonehot_origin_y==adv_target]
class_y = deonehot_origin_y[deonehot_origin_y==adv_target]
class_y_one_hot = origin_y[deonehot_origin_y==adv_target]
other_x = origin_x[deonehot_origin_y!=adv_target]
other_raw_x = origin_raw_x[deonehot_origin_y!=adv_target]
other_y = origin_y[deonehot_origin_y!=adv_target]
# print(class_x.shape)
# print(class_y_one_hot.shape)
# save_tensor_images_cifar10_unnorm(class_x, 'debug_imgs/origin')
not_target_x = origin_x[deonehot_origin_y!=adv_target]
not_target_raw_x = origin_raw_x[deonehot_origin_y!=adv_target]
not_target_y_one_hot = origin_y[deonehot_origin_y!=adv_target]

class_data_index_list = np.where(deonehot_origin_y==adv_target)[0]
# print(class_data_index_list)
bd_attack = args.attack
# patch_mask_path = str(TRIGGER_RESOURCE_DIR / "label-consistent/test/adv_dataset_ood_32/cifar10_train.npy")
patch_mask_path = str(TRIGGER_RESOURCE_DIR / "label-consistent/test/adv_dataset_ood_32_svhn/svhn_train.npy")
attack_target = adv_target
ds_preprocess = get_preprocess_function(ds, device)

tmp_replace_images = np.load(patch_mask_path)
# print(len(origin_x), len(tmp_replace_images))
tmp_class_replace_images = tmp_replace_images[deonehot_origin_y==adv_target]
# save_tensor_images_cifar10_unnorm(torch.from_numpy(tmp_class_replace_images), 'debug_imgs/origin_replace')
np.save(f'tmp_patch_images_{args.gpu_idx}.npy', tmp_class_replace_images)

patch_mask_path = f'tmp_patch_images_{args.gpu_idx}.npy'


poison_generate_function = get_poisoned_function(bd_attack, patch_mask_path, attack_target, ds_preprocess, device, ds)
print(torch.unique(class_x))
print('test')
bd_class_x, bd_class_y_one_hot = generate_poisoned_samples(bd_attack, class_x, class_y_one_hot, patch_mask_path=patch_mask_path, attack_target=attack_target, preprocess=ds_preprocess, device=device, ds=ds)
save_imgs(bd_class_x, 'saved_images_sig')
print('sleep', torch.unique(bd_class_x))

bd_class_y = torch.argmax(bd_class_y_one_hot, dim=1)
image_save_dir = "./saved_images_refer_0"
os.makedirs(image_save_dir, exist_ok=True)
replace_class_x = copy.deepcopy(class_x)
# saved_imgs = bd_class_x
# mean = torch.tensor([0.4377, 0.4438, 0.4728]).view(3, 1, 1)
# std = torch.tensor([0.198, 0.201, 0.197]).view(3, 1, 1)
# # 逐张图像处理并保存
# for i in range(saved_imgs.shape[0]):
#     img = saved_imgs.detach().cpu()[i]
#     # 反归一化
#     img = img * std + mean
#     # 裁剪到[0,1]以避免越界（有时加减浮点数误差会超出范围）
#     img = torch.clamp(img, 0, 1)
#     # 保存
#     image_save_path = os.path.join(image_save_dir, f"gene_image_{i}.png")
#     torchvision.utils.save_image(img, image_save_path)

initial_fitness, _ = compute_uncertainty_label_only(
    model=classifier,
    data=bd_class_x,
    device=device,
    num_classes=10,
    T=20,
    batch_size=256,
    transform=tta_transform,
)
topk = torch.topk(initial_fitness, budget+1).indices
other_bd_class_x_indices = [i for i in range(len(bd_class_x)) if i not in topk] 
# print('------------')
# print(topk)
# print(len(bd_class_x))
tmp_bd_class_x = bd_class_x[topk].clone()
tmp_other_bd_class_x = bd_class_x[other_bd_class_x_indices].clone()
# print(len(topk))
# print(len(other_bd_class_x_indices))

if opti_epoch == 0:
    poisoned_test_data = tmp_bd_class_x

else:
    poisoned_test_data = evolve_images(
                                    data=tmp_bd_class_x,
                                    raw_data=replace_class_x,
                                    label = bd_class_y_one_hot[topk],
                                    classifier=classifier,
                                    device=device,
                                    mode=args.mode,  # 或 'entropy'
                                    population_size=len(tmp_bd_class_x),
                                    noise_std=0.005,
                                    generations=opti_epoch,
                                    min_val=min_value.to(device), 
                                    max_val=max_value.to(device),
                                    attacker=attacker,
                                    poison_gene_func=poison_generate_function,
                                    initial_topk=topk
                                )

print(torch.unique(poisoned_test_data))
poisoned_test_data = merge_tensors_by_index(poisoned_test_data, tmp_other_bd_class_x, topk, other_bd_class_x_indices)
image_save_dir = "./saved_images_refer_1"
os.makedirs(image_save_dir, exist_ok=True)

saved_imgs = poisoned_test_data
mean = torch.tensor([0.4377, 0.4438, 0.4728]).view(3, 1, 1)
std = torch.tensor([0.198, 0.201, 0.197]).view(3, 1, 1)
# 逐张图像处理并保存
for i in range(saved_imgs.shape[0]):
    img = saved_imgs.detach().cpu()[i]
    # 反归一化
    img = img * std + mean
    # 裁剪到[0,1]以避免越界（有时加减浮点数误差会超出范围）
    img = torch.clamp(img, 0, 1)
    # 保存
    image_save_path = os.path.join(image_save_dir, f"gene_image_{i}.png")
    torchvision.utils.save_image(img, image_save_path)
# poisoned_test_data = torch.cat((poisoned_test_data, tmp_other_bd_class_x), dim=0)
# print(poisoned_test_data.shape)
# poisoned_test_data = bd_class_x[top_k]
# poisoned_test_data = bd_class_x
# print('optimized_x')
# print(type(poisoned_test_data))
# print(poisoned_test_data.dtype)
# print(torch.unique(poisoned_test_data))
# save_tensor_images_cifar10_unnorm(poisoned_test_data, 'debug_imgs/optimized')

# if isinstance(adv_attack_args.model, list):
#     tested_surrogate_model = adv_attack_args.model[0]
# else:
#     tested_surrogate_model = adv_attack_args.model


# print('-------------')
surrogate_class_acc, surrogate_class_entropy_list, _, surrogate_class_chosen, surrogate_class_confi_list = evaluate_classifier_with_entropy(classifier, poisoned_test_data, class_y_one_hot[:len(poisoned_test_data)], device, selct_number)
poisoned_top_values, _ = torch.topk(surrogate_class_entropy_list, budget)
# print(poisoned_top_values)
# 000000000000000000000000000000
_, surrogate_top_k_entropy_indices = torch.topk(surrogate_class_entropy_list, budget)
_, surrogate_least_k_confi_indices = torch.topk(surrogate_class_confi_list, budget, largest=False)


surrogate_top_k_entropy_indices = surrogate_top_k_entropy_indices.detach().cpu().numpy()
surrogate_least_k_confi_indices = surrogate_least_k_confi_indices.detach().cpu().numpy()

# print(surrogate_top_k_entropy_indices)
surrogate_entropy_data = poisoned_test_data[surrogate_top_k_entropy_indices].detach().cpu()
surrogate_entropy_label = class_y_one_hot[surrogate_top_k_entropy_indices].detach().cpu()
save_imgs(surrogate_entropy_data, 'saved_images_poisoned_1')
# time.sleep(100000)
surrogate_entropy_index_list = class_data_index_list[surrogate_top_k_entropy_indices]

all_indices = list(range(len(poisoned_test_data)))
# print(all_indices)
# print(surrogate_top_k_entropy_indices)
other_indices = torch.tensor([i for i in all_indices if i not in surrogate_top_k_entropy_indices])

# Select the remaining data not chosen by surrogate_top_k_entropy_indices
other_data = class_x[other_indices].detach().cpu()
other_label = class_y_one_hot[other_indices].detach().cpu()
other_index_list = class_data_index_list[other_indices]


# 拼接数据和索引
num_surrogate = surrogate_entropy_data.size(0)
original_indices = torch.arange(num_surrogate)
all_target_data = torch.cat([surrogate_entropy_data, other_data], dim=0)

image_save_dir = "./saved_images_poisoned"
os.makedirs(image_save_dir, exist_ok=True)

saved_imgs = surrogate_entropy_data
mean = torch.tensor([0.4377, 0.4438, 0.4728]).view(3, 1, 1)
std = torch.tensor([0.198, 0.201, 0.197]).view(3, 1, 1)
# 逐张图像处理并保存
for i in range(saved_imgs.shape[0]):
    img = saved_imgs.detach().cpu()[i]
    # 反归一化
    img = img * std + mean
    # 裁剪到[0,1]以避免越界（有时加减浮点数误差会超出范围）
    img = torch.clamp(img, 0, 1)
    # 保存
    image_save_path = os.path.join(image_save_dir, f"gene_image_{i}.png")
    torchvision.utils.save_image(img, image_save_path)

image_save_dir = "./saved_images_other"
os.makedirs(image_save_dir, exist_ok=True)

saved_imgs = other_data
mean = torch.tensor([0.4377, 0.4438, 0.4728]).view(3, 1, 1)
std = torch.tensor([0.198, 0.201, 0.197]).view(3, 1, 1)
# 逐张图像处理并保存
for i in range(saved_imgs.shape[0]):
    img = saved_imgs.detach().cpu()[i]
    # 反归一化
    img = img * std + mean
    # 裁剪到[0,1]以避免越界（有时加减浮点数误差会超出范围）
    img = torch.clamp(img, 0, 1)
    # 保存
    image_save_path = os.path.join(image_save_dir, f"gene_image_{i}.png")
    torchvision.utils.save_image(img, image_save_path)

all_target_label = class_y_one_hot
print(len(all_target_data), len(class_x))
if opti_epoch==-1:
    all_target_data = class_x
all_data = torch.cat([all_target_data, not_target_x], dim=0)
all_label = torch.cat([all_target_label, not_target_y_one_hot], dim=0)

benign_data = torch.cat([other_data, not_target_x], dim=0)
benign_label = torch.cat([other_label, not_target_y_one_hot], dim=0)
surrogate_class_acc, surrogate_class_entropy_list, _, surrogate_class_chosen, surrogate_class_confi_list = evaluate_classifier_with_entropy(classifier, benign_data, benign_label, device,select_number=500)
benign_top_values, _ = torch.topk(surrogate_class_entropy_list, 500)
# print(torch.sort(benign_top_values).values[:20])

succ_numbers = count_topk_from_a(poisoned_top_values, benign_top_values, 500)
print(succ_numbers)


# classifier = dataset.get_classifier(model_rng)

# # checkpoint_path = 'exp_results/black_box_finetune/cifar10/entropy/0.01/label_consistent/2/entropy/50/0.3/1/models/iter_59.pth'
# checkpoint_path = str(TRAINED_MODELS_DIR / "resnet18_al_sgd_0/run_1/best.pth")
# if os.path.exists(checkpoint_path):
#     checkpoint = torch.load(checkpoint_path, map_location=device)
#     classifier.load_state_dict(checkpoint)
        
        
# # 将模型移动到指定设备
# classifier.to(device)
# surrogate_class_acc, surrogate_class_entropy_list, _, surrogate_class_chosen, surrogate_class_confi_list = evaluate_classifier_with_entropy(classifier, poisoned_test_data, class_y_one_hot[:len(poisoned_test_data)], device, selct_number)
# poisoned_top_values, _ = torch.topk(surrogate_class_entropy_list, budget)
# benign_data = torch.cat([other_data, not_target_x], dim=0)
# benign_label = torch.cat([other_label, not_target_y_one_hot], dim=0)
# surrogate_class_acc, surrogate_class_entropy_list, _, surrogate_class_chosen, surrogate_class_confi_list = evaluate_classifier_with_entropy(classifier, benign_data, benign_label, device,select_number=500)
# benign_top_values, _ = torch.topk(surrogate_class_entropy_list, 500)

# succ_numbers = count_topk_from_a(poisoned_top_values, benign_top_values, 500)
# print(succ_numbers)




# with open(f"alalib/configs/{args.dataset.lower()}_20.yaml", 'r') as f:
#     config = yaml.load(f, yaml.Loader)
# config["current_run_info"] = args.__dict__

# DatasetClass = get_dataset_by_name(ds)
# preprocess = get_preprocess_function(ds, device)

# dataset = DatasetClass(args.data_folder, config, pool_rng, args.encoded)
# model_rng = torch.Generator()
# model_rng.manual_seed(model_seed)

# # csv_filename = "results_lc.csv"


# classifier = dataset.get_classifier(model_rng)

# # checkpoint_path = 'exp_results/black_box_finetune/cifar10/entropy/0.01/label_consistent/2/entropy/50/0.3/1/models/iter_59.pth'
# checkpoint_path = str(TRAINED_MODELS_DIR / "resnet20_al_sgd_0/run_1/best.pth")
# if os.path.exists(checkpoint_path):
#     checkpoint = torch.load(checkpoint_path, map_location=device)
#     classifier.load_state_dict(checkpoint)
        
        
# # 将模型移动到指定设备
# classifier.to(device)
# surrogate_class_acc, surrogate_class_entropy_list, _, surrogate_class_chosen, surrogate_class_confi_list = evaluate_classifier_with_entropy(classifier, poisoned_test_data, class_y_one_hot[:len(poisoned_test_data)], device, selct_number)
# poisoned_top_values, _ = torch.topk(surrogate_class_entropy_list, budget)
# benign_data = torch.cat([other_data, not_target_x], dim=0)
# benign_label = torch.cat([other_label, not_target_y_one_hot], dim=0)
# surrogate_class_acc, surrogate_class_entropy_list, _, surrogate_class_chosen, surrogate_class_confi_list = evaluate_classifier_with_entropy(classifier, benign_data, benign_label, device,select_number=500)
# benign_top_values, _ = torch.topk(surrogate_class_entropy_list, 500)

# succ_numbers = count_topk_from_a(poisoned_top_values, benign_top_values, 500)
# print(succ_numbers)

# 打乱顺序
shuffle_indices = torch.randperm(all_data.size(0))
shuffled_data = all_data[shuffle_indices]
shuffled_label = all_label[shuffle_indices]

surrogate_in_shuffled = (shuffle_indices[:, None] == original_indices).nonzero(as_tuple=False)[:, 0]



pkl_save_dir = 'outputs_eccv/black_svhn/dataset_%s_attack_%s_target_%s_budget_%s_iter_%s'%(args.dataset, args.attack, adv_target, budget, opti_epoch)
if not os.path.exists(pkl_save_dir):
    os.makedirs(pkl_save_dir)
    
with open(os.path.join(pkl_save_dir,'labeled_x.pkl'), 'wb') as f:
    pickle.dump(train_x, f)
# with open(os.path.join(pkl_save_dir,'s_e_index_%s.pkl'%adv_target), 'wb') as f:
#     pickle.dump(surrogate_entropy_index_list, f)
with open(os.path.join(pkl_save_dir,'labeled_y.pkl'), 'wb') as f:
    pickle.dump(train_y, f)

with open(os.path.join(pkl_save_dir,'unlabeled_x.pkl'), 'wb') as f:
    pickle.dump(shuffled_data, f)

with open(os.path.join(pkl_save_dir,'unlabeled_y.pkl'), 'wb') as f:
    pickle.dump(shuffled_label, f)

with open(os.path.join(pkl_save_dir,'poisoned_index.pkl'), 'wb') as f:
    pickle.dump(surrogate_in_shuffled, f)
    
with open(os.path.join(pkl_save_dir,'poisoned_x.pkl'), 'wb') as f:
    pickle.dump(surrogate_entropy_data, f)

with open(os.path.join(pkl_save_dir,'poisoned_y.pkl'), 'wb') as f:
    pickle.dump(surrogate_entropy_label, f)

# save_imgs = denormalize_and_to_uint8(surrogate_entropy_data)
# print(save_imgs.shape)
# imgs_save_dir = 'imgs_debug'
# import shutil 
# shutil.rmtree(imgs_save_dir)
# if not os.path.exists(imgs_save_dir):
#     os.makedirs(imgs_save_dir)
# save_images(save_imgs, imgs_save_dir)