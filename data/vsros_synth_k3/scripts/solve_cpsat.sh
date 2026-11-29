#!/bin/bash
# solve_cpsat.sh SPEC OUT_SCHED.json : Amendment A3 primary arm "XPU-RT (CP-SAT warm-best)": --solver cpsat --cpsat-time-limit 120
# --core-time-price auto, XPURT_CPSAT_WARM=best (warm-start hint, cherry-pick of vsros-k3 00de2e8), 4 workers;
# otherwise as solve.sh (k3_mmkopt group profiles, contract with k3ir_group). Log OUT.log.
set -e
export PATH=/usr/local/bin:/usr/bin:/bin
K=/scratch2/dima/vsros_sweep/k3_synth
G=/scratch2/dima/k3_mmkopt/work/gen_iso; SPEC=$(readlink -f $1); OUT=$(readlink -m $2)
X=$K/XPU-RT
NAME=$(basename $SPEC .json)
mkdir -p $K/work/solve_in; cp $SPEC $K/work/solve_in/$NAME.json
( cd $X && flock /scratch2/dima/vsros_sweep/.solve_lock env XPURT_GEN_ROOT=$G XPURT_CODEGEN_CONTRACT=$K/work/contract_k3ir_mm.json XPURT_CPSAT_PYTHON=/scratch2/dima/k3_rt/venv/bin/python XPURT_CPSAT_WARM=best XPURT_CPSAT_WORKERS=4 OMP_NUM_THREADS=4 \
  nice -n 10 /scratch2/dima/k3_rt/venv/bin/python scripts/run_xpurt_schedule.py --networks-json $K/work/solve_in/$NAME.json \
  --solver cpsat --cpsat-time-limit 120 --time-limit 120 --profiled --core-time-price auto > ${OUT%.json}.log 2>&1 ) || { tail -5 ${OUT%.json}.log; exit 1; }
S=$(ls -t $X/schedules/scheduled_${NAME}_*profiled.json | head -1)
cp $S $OUT; rm -f $S $X/plots/${NAME}_*profiled.png
grep -iE "status|makespan|warm|misses" ${OUT%.json}.log | tail -6
