#!/bin/bash
# host: solve.sh NAME PROFILE.json WORKLOAD.json [SOLVERS] : xw_vq_devices gen + spec, then XPU-RT CP-SAT warm-best (A9
# settings, Q478: CPSAT limit 3600 s, outer wall 3 h covering the warm-best pickers) and/or auto; tables + planned metrics.
XR=${XPURT_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)}   # XPU-RT checkout (default: this one)
set -uo pipefail
V=${XPURT_STUDY_ROOT:-$HOME/xpurt_studies}/vq_integ; X=$XR; T=$X/runtime/walker/tools/xw_vq_devices.py; P=${PY:-python3}
N=$1; PROF=$2; WL=$3; SOLVERS=${4:-cpsat auto}; O=$V/solve/$N; mkdir -p $O
export PATH=/usr/local/bin:/usr/bin:/bin OMP_NUM_THREADS=1 XPURT_CODEGEN_CONTRACT=$X/data/k3_mmkopt/contract_k3ir_mm.json XPURT_UNSUPPORTED_PENALTY_MS=100000
python3 $T gen $PROF --out $O/gen > $O/offered.json && python3 $T spec $WL --gen $O/gen --out $O/spec_$N.json || exit 1
for s in $SOLVERS; do
  rm -f $X/schedules/scheduled_spec_${N}_${s}_profiled.json
  t0=$(date +%s)
  ( cd $X; ulimit -v 16000000
    if [ $s = cpsat ]; then export XPURT_CPSAT_WARM=best XPURT_CPSAT_FALLBACK=hint XPURT_CPSAT_WORKERS=4 XPURT_CPSAT_PYTHON=$P; A="--cpsat-time-limit ${CPSAT_LIM:-3600}"; else A=""; fi
    timeout ${SOLVE_WALL:-10800} nice $P scripts/run_xpurt_schedule.py --networks-json $O/spec_$N.json --solver $s $A --profiled --core-time-price auto > $O/solve_$s.log 2>&1 )
  echo "[$N $s] wall $(( $(date +%s) - t0 )) s"
  R=$X/schedules/scheduled_spec_${N}_${s}_profiled.json
  [ -f $R ] || { echo "[$N $s] no schedule"; continue; }
  cp $R $O/sched_$s.json
  python3 $T table $O/sched_$s.json $O/spec_$N.json ${GROUPS_JSON:-$V/solve/groups.json} --out $O/$s.table --nodes ${NODES:-clipseg=clip,viplanner=vipl,da2=da2} --epochs 200 --warm 2 \
    --comment "vq-integ (vq-offload tools) $N: XPU-RT $s schedule (perception-makespan objective; $PROF, $WL)" > $O/planned_$s.json
  echo "[$N $s] $(grep -E 'misses=|cpsat status|makespan' $O/solve_$s.log | tail -2 | cut -c1-200)"
done
