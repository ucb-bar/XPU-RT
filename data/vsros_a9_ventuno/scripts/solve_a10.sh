#!/bin/bash
# A12b A10 cell: CP-SAT warm-best solve (declared settings, solve lock) of a10x/cells/FAM/spec.json, then table + warm
A=/scratch2/dima/vsros_sweep/a9_ventuno; X=$A/xpurt; P=/scratch2/dima/k3_rt/venv/bin/python
FAM=$1; C=$A/a10x/cells/$FAM; source $C/env.sh
export PATH=/usr/local/bin:/usr/bin:/bin VQ_A9_CORES
export XPURT_CODEGEN_CONTRACT=$X/data/k3_mmkopt/contract_k3ir_mm.json XPURT_UNSUPPORTED_PENALTY_MS=100000 OMP_NUM_THREADS=1
export XPURT_CPSAT_WARM=best XPURT_CPSAT_FALLBACK=hint XPURT_CPSAT_WORKERS=4 XPURT_CPSAT_PYTHON=/scratch2/dima/k3_rt/venv/bin/python
NAME=a12a10_${FAM}; cp $C/spec.json $X/specs_a9_$NAME.json; rm -f $X/schedules/scheduled_*${NAME}_cpsat_profiled.json
( ulimit -v 25000000; cd $X && flock /scratch2/dima/vsros_sweep/.solve_lock nice timeout 3600 $P scripts/run_xpurt_schedule.py \
    --networks-json $X/specs_a9_$NAME.json --solver cpsat --cpsat-time-limit 120 --profiled --core-time-price auto > $C/solve.log 2>&1 )
R=$(ls -t $X/schedules/scheduled_*${NAME}_cpsat_profiled.json 2>/dev/null | head -1)
[ -f "$R" ] || { echo "[$FAM A10] no schedule: $(tail -3 $C/solve.log | tr '\n' ' ' | cut -c1-300)"; exit 1; }
cp $R $C/sched.json; $P $A/scripts/mk_a10.py table $FAM > /dev/null && echo "[$FAM A10] $(grep -E 'cpsat status=|FALLBACK to the hint' $C/solve.log | tail -1 | cut -c1-80) misses $(grep -E 'window misses=' $C/solve.log | tail -1 | grep -o 'misses=[0-9]*')"
