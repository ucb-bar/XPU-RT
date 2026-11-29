#!/bin/bash
# solve.sh GENROOT SPEC OUT_SCHED.json [extra args] : XPU-RT solve in the xpurt-memctn worktree (heft_edf, core-time
# price auto, as the k3_mmkopt solves); XPURT_MEMCTN=<params> switches the contention-aware decode on.
set -e
G=$(readlink -f $1); SPEC=$(readlink -f $2); OUT=$(readlink -m $3); shift 3
X=/scratch2/dima/xpurt_memctn/XPU-RT
NAME=$(basename $SPEC .json)__$$
TMP=$(mktemp -d /scratch2/dima/xpurt_memctn/work/.solve.XXXX); cp $SPEC $TMP/$NAME.json
S=$X/schedules/scheduled_${NAME}_${SOLVER:-heft_edf}_profiled.json
( cd $X && OMP_NUM_THREADS=1 XPURT_GEN_ROOT=$G XPURT_CODEGEN_CONTRACT=/scratch2/dima/k3_mmkopt/work/contract_k3ir_mm.json \
  /scratch2/dima/k3_rt/venv/bin/python scripts/run_xpurt_schedule.py --networks-json $TMP/$NAME.json --solver ${SOLVER:-heft_edf} \
  --time-limit ${TL:-60} --profiled --core-time-price auto "$@" > ${OUT%.json}.log 2>&1 ) || { tail -5 ${OUT%.json}.log; exit 1; }
cp $S $OUT; rm -rf $TMP $S ${S%.json}_*.json $X/plots/${NAME}_*_profiled.png
grep -E "auto: selected|-> " ${OUT%.json}.log | head -2
