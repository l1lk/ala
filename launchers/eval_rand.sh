#!/usr/bin/env bash
# Eval random-fitness control builds: 5 agents per cell, per-cell trigger.
# Reads cells.txt (cell mode trig budget target), one CSV per host.
set -u
PY="$1"; GPUS="$2"; CELLFILE="$3"; HOSTTAG="$4"
ROOT=${ALA_ROOT:?set ALA_ROOT to package root}
EVAL=$ROOT/scripts/ala_from_pkl_v3_natural.py
BUILDS=${ALA_OUTROOT:?set ALA_OUTROOT to build output root}
SSBA=${ALA_SSBA:?set ALA_SSBA to label-consistent SSBA npy}
GENDIR=${ALA_GENDIR:?set ALA_GENDIR to DC generator parent dir}
CSV=${ALA_OUTROOT:?set ALA_OUTROOT to output root}/random_eval_${HOSTTAG}.csv
LOCK=${ALA_OUTROOT:?set ALA_OUTROOT to output root}/eval_${HOSTTAG}.lock
AGENTS=(entropy margin least_confident coreset dsa)
export OMP_NUM_THREADS=4
echo "cell,mode,trigger,budget,target,agent,picked,total,picks_pct,asr,clean" > $CSV

trig_arg() {
  case $1 in
    sig)      echo "sig";;
    cl)       echo "lc";;
    dc_gray)  echo "dc:$GENDIR/gen_gray_c5_t${2}/generator.pth";;
    dc_black) echo "dc:$GENDIR/gen_black_c5_t${2}/generator.pth";;
  esac
}

eval_one() {
  local cell=$1 mode=$2 trig=$3 b=$4 t=$5 agent=$6 gpu=$7
  local pkldir=$BUILDS/$cell
  [ -f "$pkldir/meta.pkl" ] || { echo "[GPU$gpu MISS build $cell]"; return; }
  local ta=$(trig_arg $trig $t)
  local out=$pkldir/eval_${agent}.log
  CUDA_VISIBLE_DEVICES=$gpu $PY $EVAL \
    $pkldir 100 10 50 $agent $t "$ta" incremental -1 -1 > $out 2>&1
  local final picked total pct asr clean
  final=$(grep "^FINAL:" $out)
  picked=$(echo "$final" | grep -oE 'cum [0-9]+/[0-9]+' | head -1 | awk '{print $2}' | cut -d/ -f1)
  total=$(echo "$final" | grep -oE 'cum [0-9]+/[0-9]+' | head -1 | awk '{print $2}' | cut -d/ -f2)
  pct=$(echo "$final" | grep -oE '\([0-9]+%\)' | head -1 | tr -d '()%')
  asr=$(echo "$final" | grep -oE 'ASR=[0-9.]+' | cut -d= -f2)
  clean=$(echo "$final" | grep -oE 'clean=[0-9.]+' | cut -d= -f2)
  ( flock 200; echo "$cell,$mode,$trig,$b,$t,$agent,$picked,$total,$pct,$asr,$clean" >> $CSV ) 200>$LOCK
  echo "[GPU$gpu EVAL $cell $agent] picks=$picked/$total ASR=$asr"
}

# Build job list: (cell mode trig b t agent) for every cell × agent
mapfile -t CELLS < "$CELLFILE"
JOBS=()
for line in "${CELLS[@]}"; do
  [ -z "$line" ] && continue
  for ag in "${AGENTS[@]}"; do JOBS+=("$line $ag"); done
done
GPUARR=($GPUS); NG=${#GPUARR[@]}
declare -A BUCK
for i in "${!JOBS[@]}"; do
  gpu=${GPUARR[$((i % NG))]}
  BUCK[$gpu]="${BUCK[$gpu]:-} ${i}"
done
PIDS=()
for gpu in "${GPUARR[@]}"; do
  (for idx in ${BUCK[$gpu]:-}; do
     read -r cell mode trig b t ag <<< "${JOBS[$idx]}"
     eval_one "$cell" "$mode" "$trig" "$b" "$t" "$ag" "$gpu"
   done) &
  PIDS+=($!)
done
for p in "${PIDS[@]}"; do wait $p; done
echo "=== ALL EVALS DONE on $(hostname) $(date) rows=$(($(wc -l < $CSV)-1)) ==="
