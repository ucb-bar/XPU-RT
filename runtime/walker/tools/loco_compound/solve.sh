#!/bin/bash
# loco-compound (from vq_power_budget/solve.sh), garden: solve.sh MODE TAG [BUDGET|step:K] : xw_vq_devices gen + spec of mode MODE (solve/prof_MODE.json, wl_MODE.json), then
# XPU-RT CP-SAT (vq-rt-gantt settings) and the walker table solve/TAG/cpsat.table.
# SOLVE=<dir> (default solve): the input / output folder under /scratch2/dima/loco_compound/board (solve_r2: the R2-15 variant)
#   BUDGET (W above idle): run_xpurt_schedule.py --power-budget BUDGET (degrades along the mode's fidelity ladder);
#   step:K: the K-th ladder step forced (util_cap.apply_step; no budget), for calibration tables; none: as written.
set -uo pipefail
V=/scratch2/dima/loco_compound/board; X=$V/XPU-RT; T=$X/runtime/walker/tools/xw_vq_devices.py; P=/scratch2/dima/k3_rt/venv/bin/python
M=$1; N=$2; B=${3:-none}; O=$V/${SOLVE:-solve}/$N; mkdir -p $O
export PATH=/usr/local/bin:/usr/bin:/bin OMP_NUM_THREADS=1 XPURT_CODEGEN_CONTRACT=$X/data/k3_mmkopt/contract_k3ir_mm.json XPURT_UNSUPPORTED_PENALTY_MS=100000
python3 $T gen $V/${SOLVE:-solve}/prof_$M.json --out $O/gen > $O/offered.json && python3 $T spec $V/${SOLVE:-solve}/wl_$M.json --gen $O/gen --out $O/spec_$N.json || exit 1
PB=""; [ -n "${UCAP:-}" ] && PB="--util-cap $UCAP"
case $B in
  none) ;;
  step:*) K=${B#step:}; $P - "$O/spec_$N.json" "$K" <<'PY' || exit 1
import json, sys
sys.path.insert(0, "/scratch2/dima/loco_compound/board/XPU-RT/xpu-rt")
import util_cap
p, k = sys.argv[1], int(sys.argv[2])
S = json.load(open(p)); st = util_cap.ladder(S)[k]
D = util_cap.apply_step(S, st); D["_forced_step"] = st
json.dump(D, open(p, "w"), indent=1)
print("forced step", st["name"])
PY
  ;;
  *) PB="$PB --power-budget $B";;
esac
rm -f $X/schedules/scheduled_spec_${N}_cpsat_profiled.json $X/schedules/scheduled_spec_${N}_cpsat_profiled.util_cap.json
t0=$(date +%s)
( cd $X; ulimit -v 16000000
  export XPURT_CPSAT_WARM=best XPURT_CPSAT_FALLBACK=hint XPURT_CPSAT_WORKERS=4 XPURT_CPSAT_PYTHON=$P
  timeout ${SOLVE_WALL:-3600} nice $P scripts/run_xpurt_schedule.py --networks-json $O/spec_$N.json --solver cpsat --cpsat-time-limit ${CPSAT_LIM:-900} \
    --profiled --core-time-price auto $PB > $O/solve.log 2>&1 ); rc=$?
echo "[$N] solve rc=$rc wall $(( $(date +%s) - t0 )) s"
R=$X/schedules/scheduled_spec_${N}_cpsat_profiled.json
[ -f $R ] || { echo "[$N] no schedule"; grep -E 'UTILCAP|POWERBUDGET' $O/solve.log | tail -12; exit 3; }
cp $R $O/sched.json; [ -f ${R%.json}.util_cap.json ] && cp ${R%.json}.util_cap.json $O/sched.util_cap.json
python3 $T table $O/sched.json $O/spec_$N.json $V/${SOLVE:-solve}/groups.json --out $O/cpsat.table --nodes ${NODES:-mpc=v4m3@S,mpcg=v4m3@G} --epochs 100 --warm 2 \
  --comment "loco-compound $N: XPU-RT cpsat schedule of mode $M (budget $B; perception-makespan objective)" > $O/planned.json || exit 1
grep -E 'UTILCAP status|POWERBUDGET step' $O/solve.log | cut -c1-220
echo "[$N] $(grep -E 'misses=|makespan=' $O/solve.log | tail -1 | cut -c1-200)"
