#!/usr/bin/env bash
# Train a Double-Cross generator on SVHN (Vicarte et al., USENIX Sec'21).
# Run from the workspace root.
: "${ALATTACK_ROOT:=/Users/wanglogntian/Documents/alattack_aaai}"
set -e

victim="$ALATTACK_ROOT/trained_models/mobilenet_svhn/run_0/best.pth"

target_list=(0)
threat_list=(gray_box)

cutoff=4.0
range=2.0
train_scale=0.75
test_scale=1.125

epochs=50
batch_size=64
lr=2e-3

for threat in "${threat_list[@]}"; do
  for target in "${target_list[@]}"; do
    out_dir="$ALATTACK_ROOT/saved_double_cross_generators/svhn_t${target}_${threat}"
    python -m poison_optimization.train_dc_generator \
      --dataset svhn \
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
