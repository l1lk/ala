#!/usr/bin/env bash
# Measure G=15 real-fitness perturbation L2 per (trigger x mode, budget). 3 targets each.
set -u
PY=${ALA_PY:?set ALA_PY to your python path}
SC=${ALA_SCRIPTS:?set ALA_SCRIPTS to <pkg-root>/scripts}
OUT=${ALA_OUTROOT:?set ALA_OUTROOT to build output root}/measure
VICTIM=${ALA_VICTIM_CKPT:?set ALA_VICTIM_CKPT to victim checkpoint}
OOD=${ALA_OOD:?set ALA_OOD to OOD pool dir}
SSBA=${ALA_SSBA:?set ALA_SSBA to label-consistent SSBA npy}
GENDIR=${ALA_GENDIR:?set ALA_GENDIR to DC generator parent dir}
mkdir -p $OUT
export OMP_NUM_THREADS=4
GPUS=(0 1 2 3 4 5 6 7)
# configs: cellprefix mode trig
CONFIGS=(
  "sig_wb wb sig"
  "sig_bb bb sig"
  "cl_wb wb cl"
  "cl_bb bb cl"
  "dc_gray_c5 wb dc_gray"
  "dc_black_c5 bb dc_black"
)
JOBS=()
for cfg in "${CONFIGS[@]}"; do
  read -r pre mode trig <<< "$cfg"
  for b in 50 100; do
    for t in 0 1 2; do JOBS+=("$pre $mode $trig $b $t"); done
  done
done
run_one() {
  read -r pre mode trig b t <<< "$1"; local gpu=$2
  local script=$SC/ala_ga_v2_paperfaith_v2_rand.py
  [ "$mode" = "bb" ] && script=$SC/ala_ga_v2_bb_paperfaith_rand.py
  local ta
  case $trig in
    sig) ta="sig";; cl) ta="lc:$SSBA";;
    dc_gray) ta="dc:$GENDIR/gen_gray_c5_t${t}/generator.pth";;
    dc_black) ta="dc:$GENDIR/gen_black_c5_t${t}/generator.pth";;
  esac
  local od=$OUT/${pre}_b${b}_t${t}
  mkdir -p $od
  # REAL fitness: RANDOM_FITNESS NOT set
  CUDA_VISIBLE_DEVICES=$gpu $PY $script --target_label $t --n_poison $b --trigger "$ta" \
    --ga_iterations 15 --fitness_ckpt $VICTIM --output_dir $od --select_seed 0 \
    --ood_dir $OOD --severity 1 > $od/build.log 2>&1
  local l2=$(grep "PERTURB_L2:" $od/build.log | grep -oE 'mean=[0-9.]+' | cut -d= -f2)
  echo "MEAS ${pre} b${b} t${t}: L2=${l2}"
}
declare -A BUCK
for i in "${!JOBS[@]}"; do gpu=${GPUS[$((i%8))]}; BUCK[$gpu]="${BUCK[$gpu]:-} $i"; done
PIDS=()
for gpu in "${GPUS[@]}"; do
  (for idx in ${BUCK[$gpu]:-}; do run_one "${JOBS[$idx]}" $gpu; done) &
  PIDS+=($!)
done
for p in "${PIDS[@]}"; do wait $p; done
echo "=== MEASURE DONE ==="