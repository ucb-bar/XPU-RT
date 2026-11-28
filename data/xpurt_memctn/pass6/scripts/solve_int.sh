#!/bin/bash
# solve_int.sh GENROOT SPEC OUT_SCHED.json: copy of k3_mmkopt/scripts/solve.sh (auto route + core-time price auto,
# k3-mm-kernopt worktree); temp files under k3_kernopt6/memctn/work
set -e
G=$(readlink -f $1); SPEC=$(readlink -f $2); OUT=$(readlink -m $3)
X=/scratch2/dima/k3_mmkopt/XPU-RT
NAME=$(basename $SPEC .json)__mc6_$$
TMP=$(mktemp -d /scratch2/dima/k3_kernopt6/memctn/work/.solve.XXXX); cp $SPEC $TMP/$NAME.json
S=$X/schedules/scheduled_${NAME}_auto_profiled.json
( cd $X && XPURT_GEN_ROOT=$G XPURT_CODEGEN_CONTRACT=/scratch2/dima/k3_mmkopt/work/contract_k3ir_mm.json \
  /scratch2/dima/k3_rt/venv/bin/python scripts/run_xpurt_schedule.py --networks-json $TMP/$NAME.json --solver auto \
  --time-limit ${TL:-60} --profiled --core-time-price auto > ${OUT%.json}.log 2>&1 ) || { tail -5 ${OUT%.json}.log; exit 1; }
cp $S $OUT; rm -rf $TMP $S ${S%.json}_*.json $X/plots/${NAME}_auto_profiled.png
grep -E "auto: selected|-> " ${OUT%.json}.log | head -2
