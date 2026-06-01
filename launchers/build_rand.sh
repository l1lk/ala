#!/usr/bin/env bash
# Random-fitness control builds. Reads a cell list, distributes across GPUs.
# Cell line format: <cellname> <script_mode wb|bb> <trigger_kind sig|cl|dc_gray|dc_black> <budget> <target>
set -u
PY="$1"; GPUS="$2"; CELLFILE="$3"
ROOT=${ALA_ROOT:?set ALA_ROOT to package root}
SC=$ROOT/scripts
OUTROOT=${ALA_OUTROOT:?set ALA_OUTROOT to build output root}
VICTIM=${ALA_VICTIM_CKPT:?set ALA_VICTIM_CKPT to victim checkpoint}
OOD=${ALA_OOD:?set ALA_OOD to OOD pool dir}
SSBA=${ALA_SSBA:?set ALA_SSBA to label-consistent SSBA npy}
GENDIR=${ALA_GENDIR:?set ALA_GENDIR to DC generator parent dir}
mkdir -p $OUTROOT
export OMP_NUM_THREADS=4

build_one() {
  local cell=$1 mode=$2 trig=$3 b=$4 t=$5 gpu=$6
  local out=$OUTROOT/$cell
  if [ -f "$out/meta.pkl" ]; then echo "[GPU$gpu skip $cell exists]"; return; fi
  mkdir -p $out
  local script=$SC/ala_ga_v2_paperfaith_v2_rand.py
  [ "$mode" = "bb" ] && script=$SC/ala_ga_v2_bb_paperfaith_rand.py
  local trigarg
  case $trig in
    sig)      trigarg="sig";;
    cl)       trigarg="lc:$SSBA";;
    dc_gray)  trigarg="dc:$GENDIR/gen_gray_c5_t${t}/generator.pth";;
    dc_black) trigarg="dc:$GENDIR/gen_black_c5_t${t}/generator.pth";;
  esac
  echo "[GPU$gpu BUILD $cell] start $(date +%H:%M:%S)"
  CUDA_VISIBLE_DEVICES=$gpu RANDOM_FITNESS=1 $PY $script \
    --target_label $t --n_poison $b --trigger "$trigarg" --ga_iterations 15 \
    --fitness_ckpt $VICTIM --output_dir $out --select_seed 0 \
    --ood_dir $OOD --severity 1 > $out/build.log 2>&1
  echo "[GPU$gpu DONE $cell] $(date +%H:%M:%S) exit=$?"
}

mapfile -t CELLS < "$CELLFILE"
GPUARR=($GPUS); NG=${#GPUARR[@]}
declare -A BUCK
for i in "${!CELLS[@]}"; do
  [ -z "${CELLS[$i]}" ] && continue
  gpu=${GPUARR[$((i % NG))]}
  BUCK[$gpu]="${BUCK[$gpu]:-} ${i}"
done
PIDS=()
for gpu in "${GPUARR[@]}"; do
  (for idx in ${BUCK[$gpu]:-}; do
     read -r cell mode trig b t <<< "${CELLS[$idx]}"
     build_one "$cell" "$mode" "$trig" "$b" "$t" "$gpu"
   done) &
  PIDS+=($!)
done
for p in "${PIDS[@]}"; do wait $p; done
echo "=== ALL BUILDS DONE on $(hostname) $(date) ==="
