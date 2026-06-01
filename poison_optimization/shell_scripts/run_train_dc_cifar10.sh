#!/usr/bin/env bash
# Train a Double-Cross generator on CIFAR-10 (Vicarte et al., USENIX Sec'21).
# Run from the workspace root.
: "${ALATTACK_ROOT:=/Users/wanglogntian/Documents/alattack_aaai}"
set -e

# Pretrained victim — use the same checkpoint that attack_al_cifar10.py loads.
victim="$ALATTACK_ROOT/trained_models/resnet18_al_sgd/run_1/best.pth"

# Sweep targets if you want one generator per class.
target_list=(0)
threat_list=(gray_box)   # add black_box to also train the BB variant

# Stealth budget (paper Section 5.1: cutoff=4, range=2 worked for 32x32).
cutoff=4.0
range=2.0
# Train scale during retraining injection vs test scale at inference time.
# Paper finds test ≈ 2 × train works well.
train_scale=0.75
test_scale=1.125

epochs=50
batch_size=64
lr=2e-3

for threat in "${threat_list[@]}"; do
  for target in "${target_list[@]}"; do
    out_dir="$ALATTACK_ROOT/saved_double_cross_generators/cifar10_t${target}_${threat}"
    python -m poison_optimization.train_dc_generator \
      --dataset cifar10 \
      --data_folder data \
      --checkpoint "$victim" \
      --threat "$threat" \
      --target_label "$target" \
      --cutoff "$cutoff" --range "$range" \
      --train_scale "$train_scale" --test_scale "$test_scale" \
      --epochs "$epochs" --batch_size "$batch_size" --lr "$lr" \
      --output_dir "$out_dir"
  done
done
