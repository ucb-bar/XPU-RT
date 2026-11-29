#!/bin/bash
# solve_mc.sh GENROOT SPEC OUT_SCHED.json [extra]: copy of xpurt_memctn/scripts/solve.sh (heft_edf, core-time price
# auto, xpurt-memctn worktree); temp files under k3_kernopt6/memctn/work. XPURT_MEMCTN=<params> switches the model on.
set -e
G=$(readlink -f $1); SPEC=$(readlink -f $2); OUT=$(readlink -m $3); shift 3
X=/scratch2/dima/xpurt_memctn/XPU-RT
NAME=$(basename $SPEC .json)__mc6_$$
TMP=$(mktemp -d /scratch2/dima/k3_kernopt6/memctn/work/.solve.XXXX); cp $SPEC $TMP/$NAME.json
S=$X/schedules/scheduled_${NAME}_${SOLVER:-heft_edf}_profiled.json
( cd $X && OMP_NUM_THREADS=1 XPURT_GEN_ROOT=$G XPURT_CODEGEN_CONTRACT=/scratch2/dima/k3_mmkopt/work/contract_k3ir_mm.json \
  /scratch2/dima/k3_rt/venv/bin/python scripts/run_xpurt_schedule.py --networks-json $TMP/$NAME.json --solver ${SOLVER:-heft_edf} \
  --time-limit ${TL:-60} --profiled --core-time-price auto "$@" > ${OUT%.json}.log 2>&1 ) || { tail -5 ${OUT%.json}.log; exit 1; }
cp $S $OUT; rm -rf $TMP $S ${S%.json}_*.json $X/plots/${NAME}_*_profiled.png
grep -E "auto: selected|-> " ${OUT%.json}.log | head -2
