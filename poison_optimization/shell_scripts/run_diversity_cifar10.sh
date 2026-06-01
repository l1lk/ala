#!/usr/bin/env bash
# Refactored from alattack_aaai/backdoor_diversity_cifar.sh.
# Run from workspace root. ALATTACK_ROOT should point at the original repo
# so paths.py can resolve datasets/checkpoints/saved_images_poisoned/etc.
set -e

attack_list=(sig)
device=1
dataset_list=(cifar10)
agent_list=(entropy)
ratio_list=(0.01)
budget_list=(50)
target_list=(2)
poison_index_file_list=(entropy)
threshold_list=(0.7)
run_id_list=(1)
iteration_list=(59)
adv_target_list=(0)
opti_epoch_list=(15)
save_dir=ga_entropy_perturb_pgd_labeled_data_ood_trigger_gene_15_v2
for attack in "${attack_list[@]}"; do
    for adv_target in "${adv_target_list[@]}"; do
        for budget in "${budget_list[@]}"; do
            for opti_epoch in "${opti_epoch_list[@]}"; do
                for dataset in "${dataset_list[@]}"; do
                    for target in "${target_list[@]}"; do
                        for agent in "${agent_list[@]}"; do
                            for ratio in "${ratio_list[@]}"; do
                                for poison_index_file in "${poison_index_file_list[@]}"; do
                                    for threshold in "${threshold_list[@]}"; do
                                        for run_id in "${run_id_list[@]}"; do
                                            for iteri in "${iteration_list[@]}"; do
                                                python -m poison_optimization.optimize_diversity_cifar10 --data_folder data --agent "$agent" --dataset "$dataset" --attack "$attack" --patch_mask_path backdoor_attack/resource/label-consistent/test/adv_dataset/cifar10_train.npy --device "$device" --query_ratio "$ratio" --run_id "$run_id" --poison_budget "$budget" --poison_index_file "$poison_index_file" --attack_target "$target" --poison_threshold "$threshold" --checkpoint "$iteri" --adv_target "$adv_target" --save_dir "$save_dir" --opti_epoch "$opti_epoch" --budget "$budget"
                                                # # python -m poison_optimization.optimize_diversity_cifar10.debug_variant  # see alattack_aaai/backdoor_debug.py --data_folder data --agent "$agent" --dataset "$dataset" --attack "$attack" --patch_mask_path backdoor_attack/resource/label-consistent/test/adv_dataset/cifar10_train.npy --device "$device" --query_ratio "$ratio" --run_id "$run_id" --poison_budget "$budget" --poison_index_file "$poison_index_file" --attack_target "$target" --poison_threshold "$threshold" --checkpoint "$iteri" --adv_target "$adv_target" --save_dir "$save_dir" --opti_epoch "$opti_epoch" --budget "$budget"
                                            done
                                        done
                                    done
                                done
                            done
                        done
                    done
                done
            done
        done
    done
done