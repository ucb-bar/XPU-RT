#!/usr/bin/env bash
# Solve one spec with every solver configuration and predict each schedule's outcome with memctn's re-timing.
#
#   memctn_solver_compare.sh SPEC.json PARAMS.json PROFILE.json OUT_DIR [CONFIG ...]
#
# CONFIG (default all): greedy heft_edf heft_edf_memctn cpsat cpsat_warmbest auto_price.
# PROFILE.json: isolated group profiles for scripts/memctn_retime.py ({"profile": {model: {kind: {width: [ms]}}}}).
# Env passes through (XPURT_GEN_ROOT, XPURT_CODEGEN_CONTRACT, XPURT_CPSAT_PYTHON, ...); PY = python to use.
# Writes OUT_DIR/sched_<spec>_<config>.json, retime_<spec>_<config>.json and a line per config on stdout:
# solve time and the worst node's predicted missed-or-dropped %.
#
# Dima's K3 stacks, for example:
#   XPURT_GEN_ROOT=data/k3_mmkopt/gen_iso XPURT_CODEGEN_CONTRACT=data/k3_mmkopt/contract_k3ir_mm.json \
#   scripts/memctn_solver_compare.sh data/k3_mmrt/specs/g_Ad.json data/xpurt_memctn/params/mcm_params_v2.json \
#       data/k3_mmkopt/profile_iso.json out/solver_cmp
set -uo pipefail
SPEC=$(realpath "$1"); PARAMS=$(realpath "$2"); PROF=$(realpath "$3"); R=$(realpath -m "$4"); shift 4
CFGS=("$@")
[[ $# -eq 0 ]] && CFGS=(greedy heft_edf heft_edf_memctn cpsat cpsat_warmbest auto_price)
X="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="${PY:-python3}"
mkdir -p "$R"; cd "$X"
T=$(basename "$SPEC" .json)
for cfg in "${CFGS[@]}"; do
    N=cmp_${T}_${cfg}; cp "$SPEC" "$R/$N.json"
    envs=(); extra=()
    case $cfg in
        greedy|heft_edf|cpsat) solver=$cfg ;;
        heft_edf_memctn) solver=heft_edf; envs=(XPURT_MEMCTN="$PARAMS") ;;
        cpsat_warmbest) solver=cpsat; envs=(XPURT_CPSAT_WARM=best) ;;
        auto_price) solver=auto; extra=(--core-time-price auto) ;;
        *) echo "unknown config $cfg" >&2; continue ;;
    esac
    t0=$(date +%s.%N)
    env "${envs[@]}" "$PY" scripts/run_xpurt_schedule.py --networks-json "$R/$N.json" --solver "$solver" \
        --time-limit 60 --cpsat-time-limit 120 --profiled "${extra[@]}" > "$R/$N.log" 2>&1; rc=$?
    t1=$(date +%s.%N)
    S=schedules/scheduled_${N}_${solver}_profiled.json
    worst=-
    if [[ $rc == 0 && -f $S ]]; then
        mv "$S" "$R/sched_$N.json"; rm -f "schedules/scheduled_${N}_${solver}_profiled_"*.json plots/"${N}"_*.png
        "$PY" scripts/memctn_retime.py "$R/sched_$N.json" "$R/$N.json" "$PARAMS" "$PROF" --epochs 4 --shed 1 \
            --json "$R/retime_$N.json" > "$R/retime_$N.txt" 2>&1
        worst=$("$PY" -c "import json,sys; d=json.load(open(sys.argv[1])); print(max(v['miss_or_drop_pct'] for v in d.values()))" "$R/retime_$N.json")
    fi
    printf "%-10s %-16s rc=%s solve_s=%.1f worst_node_missed_or_dropped=%s%%\n" "$T" "$cfg" "$rc" \
        "$(echo "$t1 - $t0" | bc)" "$worst"
done
