#!/bin/bash
# A9 VENTUNO: CP-SAT warm-best solve of one cell (the declared XPU-RT configuration, A3/A3a/A4), under the study-wide
# solve lock, then the walker table.
A=/scratch2/dima/vsros_sweep/a9_ventuno; X=$A/xpurt; P=/scratch2/dima/k3_rt/venv/bin/python
export PATH=/usr/local/bin:/usr/bin:/bin VQ_A9=1 VQ_A9_CORES="B=0,1,3;L=4,5,6,7"
export XPURT_CODEGEN_CONTRACT=$X/data/k3_mmkopt/contract_k3ir_mm.json XPURT_UNSUPPORTED_PENALTY_MS=100000 OMP_NUM_THREADS=1
export XPURT_CPSAT_WARM=best XPURT_CPSAT_FALLBACK=hint XPURT_CPSAT_WORKERS=4 XPURT_CPSAT_PYTHON=/scratch2/dima/k3_rt/venv/bin/python
FAM=$1; O=$A/solve/$FAM; mkdir -p $O; NAME=a12vq_${FAM}
cp $A/specs/$FAM.json $X/specs_a9_$NAME.json 2>/dev/null || { mkdir -p $X; cp $A/specs/$FAM.json $X/specs_a9_$NAME.json; }
rm -f $X/schedules/scheduled_*${NAME}_cpsat_profiled.json
( ulimit -v 25000000; cd $X && flock /scratch2/dima/vsros_sweep/.solve_lock nice timeout 3600 $P scripts/run_xpurt_schedule.py \
    --networks-json $X/specs_a9_$NAME.json --solver cpsat --cpsat-time-limit 120 --profiled --core-time-price auto > $O/solve.log 2>&1 )
R=$(ls -t $X/schedules/scheduled_*${NAME}_cpsat_profiled.json 2>/dev/null | head -1)
[ -f "$R" ] || { echo "[$FAM] no schedule: $(tail -3 $O/solve.log | tr '\n' ' ' | cut -c1-300)"; exit 1; }
cp $R $O/sched.json
$P $A/scripts/mk_a9.py table $FAM $O/sched.json > /dev/null && echo "[$FAM] $(grep -E 'cpsat status|FALLBACK' $O/solve.log | tail -1 | cut -c1-120) -> walker/$FAM.table"
