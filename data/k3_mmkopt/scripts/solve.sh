#!/bin/bash
# solve.sh GENROOT SPEC OUT_SCHED.json : XPU-RT solve (auto route + core-time price auto, as the k3_stacks solves)
# in the k3-mm-runtime worktree, contract with k3ir_group; log OUT.log
set -e
G=$(readlink -f $1); SPEC=$(readlink -f $2); OUT=$(readlink -m $3)
X=/scratch2/dima/k3_mmkopt/XPU-RT
NAME=$(basename $SPEC .json)__$$
TMP=$(mktemp -d /scratch2/dima/k3_mmkopt/work/.solve.XXXX); cp $SPEC $TMP/$NAME.json
S=$X/schedules/scheduled_${NAME}_auto_profiled.json
( cd $X && XPURT_GEN_ROOT=$G XPURT_CODEGEN_CONTRACT=/scratch2/dima/k3_mmkopt/work/contract_k3ir_mm.json \
  /scratch2/dima/k3_rt/venv/bin/python scripts/run_xpurt_schedule.py --networks-json $TMP/$NAME.json --solver auto \
  --time-limit ${TL:-60} --profiled --core-time-price auto > ${OUT%.json}.log 2>&1 ) || { tail -5 ${OUT%.json}.log; exit 1; }
cp $S $OUT; rm -rf $TMP $S ${S%.json}_*.json $X/plots/${NAME}_auto_profiled.png
grep -E "auto: selected|-> " ${OUT%.json}.log | head -2
