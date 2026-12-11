#!/bin/bash
# power-pareto (from case-tables solve_case.sh), garden: solve_pp.sh TAG : xw_vq_devices gen + spec of solve/prof_$PP_PROF.json
# / wl_$PP_PROF.json, XPU-RT CP-SAT (util cap 0.91, case-tables settings), walker table solve/TAG/cpsat.table; with PP_EPS
# (W, dynamic mean power cap) / PP_PEAK (W, peak cap on overlapping active power) the profiled power constraints
# (XPURT_POWER_CONSTRAINTS); then solve/TAG/power.json (power_budget.schedule_power on the spec: profiled when the
# profile has energies) and planned.json. Exit 3: no schedule.
set -uo pipefail
V=/scratch2/dima/power_pareto; X=$V/XPU-RT; T=$X/runtime/walker/tools/xw_vq_devices.py; P=/scratch2/dima/k3_rt/venv/bin/python
N=$1; O=$V/solve/$N; mkdir -p $O; PF=${PP_PROF:-$N}
export PATH=/usr/local/bin:/usr/bin:/bin OMP_NUM_THREADS=1 XPURT_CODEGEN_CONTRACT=$X/data/k3_mmkopt/contract_k3ir_mm.json XPURT_UNSUPPORTED_PENALTY_MS=100000
python3 $T gen $V/solve/prof_$PF.json --out $O/gen > $O/offered.json && python3 $T spec $V/solve/wl_$PF.json --gen $O/gen --out $O/spec_$N.json || exit 1
if [ -n "${PP_EPS:-}${PP_PEAK:-}" ]; then
  python3 - $O/spec_$N.json $O/power_constraints.json "${PP_EPS:-}" "${PP_PEAK:-}" <<'PY' || exit 1
import json, sys
S = json.load(open(sys.argv[1])); e, p = sys.argv[3], sys.argv[4]
json.dump({"profile": S["hardware"].get("power_profile") or {}, "H_ms": S["hyperperiod_ms"],
           "energy_cap_W": float(e) if e else None, "peak_cap_W": float(p) if p else None}, open(sys.argv[2], "w"), indent=1)
PY
  export XPURT_POWER_CONSTRAINTS=$O/power_constraints.json
fi
rm -f $X/schedules/scheduled_spec_${N}_cpsat_profiled.json $X/schedules/scheduled_spec_${N}_cpsat_profiled.util_cap.json
t0=$(date +%s)
( cd $X; ulimit -v 16000000
  export XPURT_CPSAT_WARM=best XPURT_CPSAT_WORKERS=4 XPURT_CPSAT_PYTHON=$P
  [ -z "${XPURT_POWER_CONSTRAINTS:-}" ] && export XPURT_CPSAT_FALLBACK=hint
  timeout ${SOLVE_WALL:-1200} nice $P scripts/run_xpurt_schedule.py --networks-json $O/spec_$N.json --solver cpsat --cpsat-time-limit ${CPSAT_LIM:-120} \
    --profiled --core-time-price auto --util-cap ${UCAP:-0.91} > $O/solve.log 2>&1 ); rc=$?
echo "[$N] solve rc=$rc wall $(( $(date +%s) - t0 )) s"
R=$X/schedules/scheduled_spec_${N}_cpsat_profiled.json
[ -f ${R%.json}.util_cap.json ] && cp ${R%.json}.util_cap.json $O/sched.util_cap.json
[ -f $R ] || { echo "[$N] no schedule"; grep -E 'UTILCAP|cpsat' $O/solve.log | tail -6; exit 3; }
cp $R $O/sched.json
python3 $T table $O/sched.json $O/spec_$N.json $V/solve/groups.json --out $O/cpsat.table --nodes ${NODES:-mpc=v4m3@S,mpcg=v4m3@G} --epochs 100 --warm 2 \
  --comment "power-pareto $N: XPU-RT cpsat schedule (util cap ${UCAP:-0.91}${PP_EPS:+, dynamic mean power <= $PP_EPS W}${PP_PEAK:+, peak <= $PP_PEAK W})" > $O/planned.json || { rm -f $O/planned.json; echo "[$N] no walker table (mixed placements of one node)"; TABFAIL=1; }
$P - $O <<'PY'
import json, sys
sys.path.insert(0, "/scratch2/dima/power_pareto/XPU-RT/xpu-rt")
import power_budget as pb
O = sys.argv[1]
S = json.load(open([f for f in __import__("glob").glob(f"{O}/spec_*.json")][0]))
D = json.load(open(f"{O}/sched.json"))["dispatches"]
p = pb.schedule_power(S, D)
S2 = dict(S, hardware=dict(S["hardware"], power_source="fitted"))
p["fitted"] = pb.schedule_power(S2, D)
json.dump(p, open(f"{O}/power.json", "w"), indent=1)
print("P_W", p["P_W"], "fitted", p["fitted"]["P_W"])
PY
grep -E 'UTILCAP status' $O/solve.log | cut -c1-220
[ -n "${TABFAIL:-}" ] && exit 4
echo "[$N] $(grep -E 'misses=|makespan=' $O/solve.log | tail -1 | cut -c1-200)"
