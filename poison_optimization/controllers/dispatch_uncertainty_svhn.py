"""Refactored from alattack_aaai/backdoor_samples_optimization_controller_svhn.py.

Path / import refactor only — algorithm unchanged.
"""
# Workspace path config (refactored from hardcoded server paths).
from paths import TRIGGER_RESOURCE_DIR

import itertools
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

# =========================
# ====== GPU 配置 ========
# =========================
GPU_LIST = [0,1,2,3,4]   # ←← 这里控制用哪些 GPU
GPU_LIST = [0,1,2,3,4,5,6,7]
# GPU_LIST = [1]
PYTHON = "python"

# =========================
# ====== 固定参数 ========
# =========================
# Refactored: original controller had stale SCRIPT pointing at the wrong
# .py file (or to a deprecated _diversity.py variant). Fixed to match
# this controller's filename-implied intent (svhn).
SCRIPT_MODULE = "poison_optimization.optimize_uncertainty_svhn"
DATA_FOLDER = "data"
PATCH_MASK_PATH = (
    str(TRIGGER_RESOURCE_DIR / "label-consistent/test/adv_dataset/cifar10_train.npy")
)
SAVE_DIR = "ga_entropy_perturb_pgd_labeled_data_ood_trigger_gene_15_v2"

# =========================
# ====== 参数列表 ========
# =========================
attack_list = ["label_consistent"]
dataset_list = ["svhn"]
agent_list = ["entropy"]
ratio_list = [0.01]
budget_list = [200]
target_list = [0]
poison_index_file_list = ["entropy"]
threshold_list = [0.7]
run_id_list = [1]
iteration_list = [59]
adv_target_list = [0,1,2,3,4,5,6,7,8,9]
opti_epoch_list = [0,1,5,10,15]

# =========================
# ====== 生成任务 ========
# =========================
tasks = []

for (
    attack,
    adv_target,
    budget,
    opti_epoch,
    dataset,
    target,
    agent,
    ratio,
    poison_index_file,
    threshold,
    run_id,
    iteration,
) in itertools.product(
    attack_list,
    adv_target_list,
    budget_list,
    opti_epoch_list,
    dataset_list,
    target_list,
    agent_list,
    ratio_list,
    poison_index_file_list,
    threshold_list,
    run_id_list,
    iteration_list,
):
    # pkl_save_dir = "outputs_eccv/svhn/%s_%s_%s_%s_blackbox_ood_32_ga_iter_%s_v2" % (
    #     attack,
    #     SAVE_DIR,
    #     adv_target,
    #     budget,
    #     opti_epoch,
    # )

    pkl_save_dir = "outputs_eccv/black_svhn/dataset_%s_attack_%s_target_%s_budget_%s_iter_%s" % (
        dataset,
        attack,
        adv_target,
        budget,
        opti_epoch,
    )

    expected_files = [
        os.path.join(pkl_save_dir, "labeled_x.pkl"),
        os.path.join(pkl_save_dir, "labeled_y.pkl"),
        os.path.join(pkl_save_dir, "unlabeled_x.pkl"),
        os.path.join(pkl_save_dir, "unlabeled_y.pkl"),
        os.path.join(pkl_save_dir, "poisoned_index.pkl"),
        os.path.join(pkl_save_dir, "poisoned_x.pkl"),
        os.path.join(pkl_save_dir, "poisoned_y.pkl"),
    ]

    if all(os.path.exists(path) for path in expected_files):
        print(f"[SKIP] outputs complete: {pkl_save_dir}")
        continue

    cmd = [
        PYTHON, "-m", SCRIPT_MODULE,
        "--data_folder", DATA_FOLDER,
        "--agent", agent,
        "--dataset", dataset,
        "--attack", attack,
        "--patch_mask_path", PATCH_MASK_PATH,
        "--query_ratio", str(ratio),
        "--run_id", str(run_id),
        "--poison_budget", str(budget),
        "--poison_index_file", poison_index_file,
        "--attack_target", str(target),
        "--poison_threshold", str(threshold),
        "--checkpoint", str(iteration),
        "--adv_target", str(adv_target),
        "--save_dir", SAVE_DIR,
        "--opti_epoch", str(opti_epoch),
        "--budget", str(budget),
    ]

    tasks.append(cmd)

print(f"[INFO] Total tasks: {len(tasks)}")

# =========================
# ====== 任务分配 ========
# =========================
gpu2tasks = {gpu: [] for gpu in GPU_LIST}
for idx, task in enumerate(tasks):
    gpu = GPU_LIST[idx % len(GPU_LIST)]
    gpu2tasks[gpu].append(task)

for gpu, tlist in gpu2tasks.items():
    print(f"[INFO] GPU {gpu}: {len(tlist)} tasks")

# =========================
# ====== GPU Worker ======
# =========================
def run_tasks_on_gpu(gpu_id, task_list):
    env = dict(**os.environ)
    env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)

    for i, cmd in enumerate(task_list):
        print(f"[GPU {gpu_id}] Running task {i+1}/{len(task_list)}")
        print(" ".join(cmd))
        try:
            subprocess.run(
                cmd,
                env=env,
                check=True
            )
        except subprocess.CalledProcessError as exc:
            print(f"[GPU {gpu_id}] Task failed (exit {exc.returncode}): {' '.join(cmd)}")
        except Exception as exc:
            print(f"[GPU {gpu_id}] Task failed with unexpected error: {exc}")

    print(f"[GPU {gpu_id}] All tasks finished")

# =========================
# ====== 并行执行 ========
# =========================
import os

with ThreadPoolExecutor(max_workers=len(GPU_LIST)) as executor:
    futures = []
    for gpu_id, task_list in gpu2tasks.items():
        futures.append(
            executor.submit(run_tasks_on_gpu, gpu_id, task_list)
        )

    for f in futures:
        f.result()

print("[INFO] All GPUs finished.")
