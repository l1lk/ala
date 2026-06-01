#!/usr/bin/env bash
# B1/B2 builds with trial seed. Args: PY GPUS CELLFILE MODE(b1|b2) SEED
# Output: ${ALA_OUTROOT:?set ALA_OUTROOT to build output root}_<mode>_s<seed>/<cell>
set -u
PY="$1"; GPUS="$2"; CELLFILE="$3"; MODE="$4"; SEED="$5"
ROOT=${ALA_ROOT:?set ALA_ROOT to package root}; SC=$ROOT/scripts
OUTROOT=${ALA_OUTROOT:?set ALA_OUTROOT to build output root}_${MODE}_s${SEED}
VICTIM=${ALA_VICTIM_CKPT:?set ALA_VICTIM_CKPT to victim checkpoint}
OOD=${ALA_OOD:?set ALA_OOD to OOD pool dir}
SSBA=${ALA_SSBA:?set ALA_SSBA to label-consistent SSBA npy}
GENDIR=${ALA_GENDIR:?set ALA_GENDIR to DC generator parent dir}
mkdir -p $OUTROOT
export OMP_NUM_THREADS=4
# per-config G=15 perturbation L2 (for B2 gaussian magnitude), key=<prefix>_b<budget>
declare -A L2
L2[cl_bb_b50]=23.55;   L2[cl_bb_b100]=26.08
L2[cl_wb_b50]=25.53;   L2[cl_wb_b100]=28.90
L2[dc_black_c5_bb_b50]=22.88; L2[dc_black_c5_bb_b100]=23.47
L2[dc_gray_c5_wb_b50]=23.36;  L2[dc_gray_c5_wb_b100]=25.08
L2[sig_bb_b50]=21.09;  L2[sig_bb_b100]=22.60
L2[sig_wb_b50]=20.82;  L2[sig_wb_b100]=23.42

build_one() {
  local cell=$1 smode=$2 trig=$3 b=$4 t=$5 gpu=$6
  local out=$OUTROOT/$cell
  [ -f "$out/meta.pkl" ] && { echo "[GPU$gpu skip $cell]"; return; }
  mkdir -p $out
  local script=$SC/ala_ga_v2_paperfaith_v2_rand.py
  [ "$smode" = "bb" ] && script=$SC/ala_ga_v2_bb_paperfaith_rand.py
  local trigarg
  case $trig in
    sig) trigarg="sig";; cl) trigarg="lc:$SSBA";;
    dc_gray) trigarg="dc:$GENDIR/gen_gray_c5_t${t}/generator.pth";;
    dc_black) trigarg="dc:$GENDIR/gen_black_c5_t${t}/generator.pth";;
  esac
  local key=${cell%_t*}
  echo "[GPU$gpu BUILD $MODE s$SEED $cell] $(date +%H:%M:%S)"
  if [ "$MODE" = "b2" ]; then
    local l2v=${L2[$key]:-}
    if [ -z "$l2v" ]; then echo "[GPU$gpu ERR no L2 for $key ($cell)]"; return; fi
    CUDA_VISIBLE_DEVICES=$gpu RANDOM_FITNESS=1 B2_GAUSSIAN_L2=$l2v $PY $script \
      --target_label $t --n_poison $b --trigger "$trigarg" --ga_iterations 15 \
      --fitness_ckpt $VICTIM --output_dir $out --select_seed $SEED \
      --ood_dir $OOD --severity 1 > $out/build.log 2>&1
  elif [ "$MODE" = "b3" ]; then
    local l2v=${L2[$key]:-}
    if [ -z "$l2v" ]; then echo "[GPU$gpu ERR no L2 for $key ($cell)]"; return; fi
    CUDA_VISIBLE_DEVICES=$gpu RANDOM_FITNESS=1 B3_PGD_L2=$l2v $PY $script \
      --target_label $t --n_poison $b --trigger "$trigarg" --ga_iterations 15 \
      --fitness_ckpt $VICTIM --output_dir $out --select_seed $SEED \
      --ood_dir $OOD --severity 1 > $out/build.log 2>&1
  else
    CUDA_VISIBLE_DEVICES=$gpu RANDOM_FITNESS=1 $PY $script \
      --target_label $t --n_poison $b --trigger "$trigarg" --ga_iterations 15 \
      --fitness_ckpt $VICTIM --output_dir $out --select_seed $SEED \
      --ood_dir $OOD --severity 1 > $out/build.log 2>&1
  fi
  echo "[GPU$gpu DONE $cell] exit=$?"
}
mapfile -t CELLS < "$CELLFILE"
GPUARR=($GPUS); NG=${#GPUARR[@]}
declare -A BUCK
for i in "${!CELLS[@]}"; do [ -z "${CELLS[$i]}" ] && continue; gpu=${GPUARR[$((i%NG))]}; BUCK[$gpu]="${BUCK[$gpu]:-} $i"; done
PIDS=()
for gpu in "${GPUARR[@]}"; do
  (for idx in ${BUCK[$gpu]:-}; do read -r cell smode trig b t <<< "${CELLS[$idx]}"; build_one "$cell" "$smode" "$trig" "$b" "$t" "$gpu"; done) &
  PIDS+=($!)
done
for p in "${PIDS[@]}"; do wait $p; done
echo "=== BUILDS DONE $MODE s$SEED on $(hostname) $(date) ==="
