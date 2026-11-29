#!/usr/bin/env python3
"""Placement study at the declared operating point: every (det unit, mpc unit) placement, best static allocation
and mode table (placeholder or given values). -> /scratch/dima/fidelity_sched/costs/placement_study.json"""
import json, os, sys, copy
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "xpu-rt"))
import fidelity as F
F.PLAN_MARGIN = 1.1
f = float(os.environ.get("F_MHZ", 100)) * 1e6
vpath = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "..", "data/fidelity_sched/values_placeholder.json")
ct = json.load(open("/scratch/dima/fidelity_sched/costs/cost_table.json"))
base = json.load(open(os.path.join(HERE, "..", "data/fidelity_sched/taskset_chain.json")))
vs = json.load(open(vpath)); probs = {m: vs["modes"][m]["prob"] for m in vs["modes"]}
P = F.single_tile_platform(); rows = []
for du in ("gemmini", "saturn"):
    for mu in ("saturn", "rocket"):
        spec = copy.deepcopy(base)
        for t in spec["tasks"]:
            if t["name"] == "det": t["unit"] = du
            if t["name"] == "mpc": t["unit"] = mu
        T = F.tasks_from_cost_table(spec, ct, f); V = F.ValueTable(T, vs)
        r = dict(det_unit=du, mpc_unit=mu)
        try:
            tab = F.build_mode_table(T, V, P)
            knob = [t for t in T if t.fixed_level is None]
            r.update(feasible=True, levels={m: a.levels for m, a in tab.items()},
                     ev=sum(probs[m] * sum(V.weighted(t.name, tab[m].levels[t.name], m) for t in knob) for m in tab),
                     util={m: round(a.schedule.lane_util["h0"], 3) for m, a in tab.items()})
        except ValueError as e:
            r.update(feasible=False, why=str(e))
        rows.append(r); print(r)
json.dump(dict(f_mhz=f / 1e6, values=vpath, rows=rows), open("/scratch/dima/fidelity_sched/costs/placement_study.json", "w"), indent=1)
