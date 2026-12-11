#!/bin/bash
# case-tables (from loco_compound/solve.sh), garden: solve_case.sh CFG : xw_vq_devices gen + spec of configuration CFG
# (tables/solve/prof_CFG.json, wl_CFG.json from mk_solve_case.py), then XPU-RT CP-SAT (run_xpurt_schedule.py; util cap on:
# the VENTUNO default 0.91) and the walker table tables/solve/CFG/cpsat.table. Exit 3: no schedule (over the cap / infeasible).
set -uo pipefail
V=/scratch2/dima/case_study/tables; X=/scratch2/dima/case_study/XPU-RT; T=$X/runtime/walker/tools/xw_vq_devices.py; P=/scratch2/dima/k3_rt/venv/bin/python
N=$1; O=$V/solve/$N; mkdir -p $O
export PATH=/usr/local/bin:/usr/bin:/bin OMP_NUM_THREADS=1 XPURT_CODEGEN_CONTRACT=$X/data/k3_mmkopt/contract_k3ir_mm.json XPURT_UNSUPPORTED_PENALTY_MS=100000
python3 $T gen $V/solve/prof_$N.json --out $O/gen > $O/offered.json && python3 $T spec $V/solve/wl_$N.json --gen $O/gen --out $O/spec_$N.json || exit 1
rm -f $X/schedules/scheduled_spec_${N}_cpsat_profiled.json $X/schedules/scheduled_spec_${N}_cpsat_profiled.util_cap.json
t0=$(date +%s)
( cd $X; ulimit -v 16000000
  export XPURT_CPSAT_WARM=best XPURT_CPSAT_FALLBACK=hint XPURT_CPSAT_WORKERS=4 XPURT_CPSAT_PYTHON=$P
  timeout ${SOLVE_WALL:-3600} nice $P scripts/run_xpurt_schedule.py --networks-json $O/spec_$N.json --solver cpsat --cpsat-time-limit ${CPSAT_LIM:-600} \
    --profiled --core-time-price auto --util-cap ${UCAP:-0.91} > $O/solve.log 2>&1 ); rc=$?
echo "[$N] solve rc=$rc wall $(( $(date +%s) - t0 )) s"
R=$X/schedules/scheduled_spec_${N}_cpsat_profiled.json
[ -f $R.util_cap.json ] 2>/dev/null; [ -f ${R%.json}.util_cap.json ] && cp ${R%.json}.util_cap.json $O/sched.util_cap.json
[ -f $R ] || { echo "[$N] no schedule"; grep -E 'UTILCAP' $O/solve.log | tail -6; exit 3; }
cp $R $O/sched.json
python3 $T table $O/sched.json $O/spec_$N.json $V/solve/groups.json --out $O/cpsat.table --nodes ${NODES:-mpc=v4m3@S,mpcg=v4m3@G} --epochs 100 --warm 2 \
  --comment "case-tables $N: XPU-RT cpsat schedule (util cap ${UCAP:-0.91}; perception-makespan objective)" > $O/planned.json || exit 1
grep -E 'UTILCAP status' $O/solve.log | cut -c1-220
echo "[$N] $(grep -E 'misses=|makespan=' $O/solve.log | tail -1 | cut -c1-200)"
