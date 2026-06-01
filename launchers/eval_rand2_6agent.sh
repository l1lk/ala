#!/usr/bin/env bash
# Eval B1/B2 builds. Args: PY GPUS CELLFILE MODE(b1|b2) SEED HOSTTAG
set -u
PY="$1"; GPUS="$2"; CELLFILE="$3"; MODE="$4"; SEED="$5"; HOSTTAG="$6"
ROOT=${ALA_ROOT:?set ALA_ROOT to package root}
EVAL=$ROOT/scripts/ala_from_pkl_v3_natural.py
BUILDS=${ALA_OUTROOT:?set ALA_OUTROOT to build output root}_${MODE}_s${SEED}
GENDIR=${ALA_GENDIR:?set ALA_GENDIR to DC generator parent dir}
CSV=${ALA_OUTROOT:?set ALA_OUTROOT to output root}/eval_${MODE}_s${SEED}_${HOSTTAG}.csv
LOCK=${ALA_OUTROOT:?set ALA_OUTROOT to output root}/eval_${MODE}_s${SEED}_${HOSTTAG}.lock
AGENTS=(random entropy margin least_confident coreset dsa)
export OMP_NUM_THREADS=4
echo "cell,smode,trigger,budget,target,agent,baseline,seed,picked,total,picks_pct,asr,clean" > $CSV

trig_arg() {
  case $1 in
    sig) echo "sig";; cl) echo "lc";;
    dc_gray) echo "dc:$GENDIR/gen_gray_c5_t${2}/generator.pth";;
    dc_black) echo "dc:$GENDIR/gen_black_c5_t${2}/generator.pth";;
  esac
}
eval_one() {
  local cell=$1 smode=$2 trig=$3 b=$4 t=$5 agent=$6 gpu=$7
  local pkldir=$BUILDS/$cell
  [ -f "$pkldir/meta.pkl" ] || { echo "[GPU$gpu MISS $cell]"; return; }
  local ta=$(trig_arg $trig $t)
  local out=$pkldir/eval_${agent}.log
  CUDA_VISIBLE_DEVICES=$gpu $PY $EVAL $pkldir 100 10 50 $agent $t "$ta" incremental -1 -1 > $out 2>&1
  local final picked total pct asr clean
  final=$(grep "^FINAL:" $out)
  picked=$(echo "$final" | grep -oE 'cum [0-9]+/[0-9]+' | head -1 | awk '{print $2}' | cut -d/ -f1)
  total=$(echo "$final" | grep -oE 'cum [0-9]+/[0-9]+' | head -1 | awk '{print $2}' | cut -d/ -f2)
  pct=$(echo "$final" | grep -oE '\([0-9]+%\)' | head -1 | tr -d '()%')
  asr=$(echo "$final" | grep -oE 'ASR=[0-9.]+' | cut -d= -f2)
  clean=$(echo "$final" | grep -oE 'clean=[0-9.]+' | cut -d= -f2)
  ( flock 200; echo "$cell,$smode,$trig,$b,$t,$agent,$MODE,$SEED,$picked,$total,$pct,$asr,$clean" >> $CSV ) 200>$LOCK
  echo "[GPU$gpu $MODE s$SEED $cell $agent] picks=$picked/$total ASR=$asr"
}
mapfile -t CELLS < "$CELLFILE"
JOBS=()
for line in "${CELLS[@]}"; do [ -z "$line" ] && continue; for ag in "${AGENTS[@]}"; do JOBS+=("$line $ag"); done; done
GPUARR=($GPUS); NG=${#GPUARR[@]}
declare -A BUCK
for i in "${!JOBS[@]}"; do gpu=${GPUARR[$((i%NG))]}; BUCK[$gpu]="${BUCK[$gpu]:-} $i"; done
PIDS=()
for gpu in "${GPUARR[@]}"; do
  (for idx in ${BUCK[$gpu]:-}; do read -r cell smode trig b t ag <<< "${JOBS[$idx]}"; eval_one "$cell" "$smode" "$trig" "$b" "$t" "$ag" "$gpu"; done) &
  PIDS+=($!)
done
for p in "${PIDS[@]}"; do wait $p; done
echo "=== EVALS DONE $MODE s$SEED on $(hostname) rows=$(($(wc -l < $CSV)-1)) ==="
