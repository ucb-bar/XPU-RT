#!/bin/bash
# solve.sh GENROOT SPEC OUT_SCHED.json [extra run_xpurt_schedule args] : XPU-RT solve in the ventuno-xpurt worktree
# (SOLVER default auto, core-time price auto, as the K3 mm solves); XPURT_MEMCTN=<params> = contention-aware decode.
set -e
G=$(readlink -f $1); SPEC=$(readlink -f $2); OUT=$(readlink -m $3); shift 3
X=/scratch2/dima/ventuno_xpurt/XPU-RT
NAME=$(basename $SPEC .json)__$$
TMP=$(mktemp -d /scratch/dima/ventuno/xpurt/xrt/.solve.XXXX); cp $SPEC $TMP/$NAME.json
S=$X/schedules/scheduled_${NAME}_${SOLVER:-auto}_profiled.json
( cd $X && XPURT_UNSUPPORTED_PENALTY_MS=${XPURT_UNSUPPORTED_PENALTY_MS:-100000} OMP_NUM_THREADS=1 XPURT_GEN_ROOT=$G XPURT_CODEGEN_CONTRACT=$X/data/k3_mmkopt/contract_k3ir_mm.json \
  /scratch2/dima/k3_rt/venv/bin/python scripts/run_xpurt_schedule.py --networks-json $TMP/$NAME.json --solver ${SOLVER:-auto} \
  --time-limit ${TL:-60} --profiled --core-time-price auto "$@" > ${OUT%.json}.log 2>&1 ) || { tail -15 ${OUT%.json}.log; exit 1; }
cp $S $OUT; rm -rf $TMP $S ${S%.json}_*.json $X/plots/${NAME}_*_profiled.png
grep -E "auto: selected|-> |miss" ${OUT%.json}.log | head -4
