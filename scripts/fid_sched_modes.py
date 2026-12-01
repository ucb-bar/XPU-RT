#!/usr/bin/env python3
"""Mode table vs best static allocation (equal schedulability) over clock f, for a value table (default: placeholder).
  python3 scripts/fid_sched_modes.py [values.json]   -> /scratch/dima/fidelity_sched/costs/mode_table_study.json"""
import json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "xpu-rt"))
import fidelity as F
F.PLAN_MARGIN = 1.1
vpath = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "..", "data/fidelity_sched/values_placeholder.json")
ct = json.load(open("/scratch/dima/fidelity_sched/costs/cost_table.json"))
TS = os.environ.get("TASKSET", "taskset")
spec = json.load(open(os.path.join(HERE, "..", f"data/fidelity_sched/{TS}.json")))
vs = json.load(open(vpath))
P = F.single_tile_platform()
probs = {m: vs["modes"][m]["prob"] for m in vs["modes"]}
rows = []
for fm in [int(x) for x in os.environ.get("FLIST", "45,50,55,60,65,70,80,100").split(",")]:
    T = F.tasks_from_cost_table(spec, ct, fm * 1e6); V = F.ValueTable(T, vs)
    try:
        tab = F.build_mode_table(T, V, P)
    except ValueError as e:
        rows.append(dict(f_mhz=fm, infeasible=str(e))); continue
    st = F.best_static(T, V, P, probs)
    knob = [t for t in T if t.fixed_level is None]
    ev_tab = sum(probs[m] * sum(V.weighted(t.name, tab[m].levels[t.name], m) for t in knob) for m in tab)
    ev_st = sum(probs[m] * sum(V.weighted(t.name, st.levels[t.name], m) for t in knob) for m in tab)
    rows.append(dict(f_mhz=fm, mode_levels={m: a.levels for m, a in tab.items()}, static_levels=st.levels,
                     ev_table=ev_tab, ev_static=ev_st, gain=ev_tab / ev_st - 1,
                     util={m: a.schedule.lane_util for m, a in tab.items()}))
    print(fm, {m: a.levels for m, a in tab.items()}, st.levels, f"gain {100*(ev_tab/ev_st-1):.1f} %")
json.dump(dict(taskset=TS, values=vpath, rows=rows), open(f"/scratch/dima/fidelity_sched/costs/mode_table_study{'' if TS == 'taskset' else '_' + TS}.json", "w"), indent=1)
