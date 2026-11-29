#!/bin/bash
# solve.sh SPEC OUT_SCHED.json : XPU-RT solve, the k3_mmrt/k3_mmkopt route (--solver auto --core-time-price auto,
# --profiled, contract with k3ir_group) in the vsros-synth XPU-RT worktree, k3_mmkopt group profiles; log OUT.log
set -e
K=/scratch2/dima/vsros_sweep/k3_synth
G=/scratch2/dima/k3_mmkopt/work/gen_iso; SPEC=$(readlink -f $1); OUT=$(readlink -m $2)
X=$K/XPU-RT
NAME=$(basename $SPEC .json)
mkdir -p $K/work/solve_in; cp $SPEC $K/work/solve_in/$NAME.json
S=$X/schedules/scheduled_${NAME}_auto_profiled.json
( cd $X && XPURT_GEN_ROOT=$G XPURT_CODEGEN_CONTRACT=$K/work/contract_k3ir_mm.json XPURT_CPSAT_WORKERS=4 OMP_NUM_THREADS=4 \
  nice -n 10 /scratch2/dima/k3_rt/venv/bin/python scripts/run_xpurt_schedule.py --networks-json $K/work/solve_in/$NAME.json \
  --solver auto --time-limit ${TL:-120} --profiled --core-time-price auto > ${OUT%.json}.log 2>&1 ) || { tail -5 ${OUT%.json}.log; exit 1; }
cp $S $OUT
grep -E "auto: selected|-> " ${OUT%.json}.log | head -2
