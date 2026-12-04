#!/bin/bash
# garden: solve.sh MODE : xw_vq_devices gen + spec, XPU-RT CP-SAT warm-best (the vq-integ solve.sh settings) -> mode table
# /scratch2/dima/vq_stairs_port/solve/MODE/cpsat.table (+ planned metrics). Uses this XPU-RT clone.
set -uo pipefail
V=/scratch2/dima/vq_stairs_port; X=$V/xpurt; T=$X/runtime/walker/tools/xw_vq_devices.py; P=/scratch2/dima/k3_rt/venv/bin/python
N=$1; PROF=$V/solve/prof_stairs_$N.json; WL=$V/solve/stairs_$N.json; O=$V/solve/$N; mkdir -p $O
export PATH=/usr/local/bin:/usr/bin:/bin OMP_NUM_THREADS=1 XPURT_CODEGEN_CONTRACT=$X/data/k3_mmkopt/contract_k3ir_mm.json XPURT_UNSUPPORTED_PENALTY_MS=100000
python3 $T gen $PROF --out $O/gen > $O/offered.json && python3 $T spec $WL --gen $O/gen --out $O/spec_stairs_$N.json || exit 1
rm -f $X/schedules/scheduled_spec_stairs_${N}_cpsat_profiled.json
( cd $X; ulimit -v 16000000; export XPURT_CPSAT_WARM=best XPURT_CPSAT_FALLBACK=hint XPURT_CPSAT_WORKERS=4 XPURT_CPSAT_PYTHON=$P
  timeout 3600 nice $P scripts/run_xpurt_schedule.py --networks-json $O/spec_stairs_$N.json --solver cpsat --cpsat-time-limit 600 --profiled --core-time-price auto > $O/solve_cpsat.log 2>&1 )
R=$X/schedules/scheduled_spec_stairs_${N}_cpsat_profiled.json
[ -f $R ] || { echo "[$N] no schedule"; tail -5 $O/solve_cpsat.log; exit 1; }
mv $R $O/sched_cpsat.json
python3 $T table $O/sched_cpsat.json $O/spec_stairs_$N.json $V/solve/groups_stairs.json --out $O/cpsat.table --epochs 200 --warm 2 \
  --comment "vq-stairs-port $N: XPU-RT cpsat schedule ($PROF, $WL)" > $O/planned_cpsat.json
echo "[$N] $(grep -E 'cpsat status|makespan' $O/solve_cpsat.log | tail -2 | cut -c1-200)"; grep -E "^e |^node" $O/cpsat.table | head -4
