#!/usr/bin/env python3
"""Policy sweep (overrun / shed / truncate) vs co-runner burst rate on the case-study task set, host simulator;
merges FireSim validation points (fid_sched_compare.py summaries) if present. Writes costs/policy_sweep.json."""
import glob, json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "xpu-rt"))
import fidelity as F, fidelity_runtime as R
TS = sys.argv[2] if len(sys.argv) > 2 else "taskset_zephyr"
F.PLAN_MARGIN = 1.1; F.SPLIT_ANYTIME = (len(sys.argv) > 3 and sys.argv[3] == "split")
ct = json.load(open("/scratch/dima/fidelity_sched/costs/cost_table.json"))
spec = json.load(open(os.path.join(HERE, "..", f"data/fidelity_sched/{TS}.json")))
VPATH = os.environ.get("VALUES", os.path.join(HERE, "..", "data/fidelity_sched/values_placeholder.json"))
vs = json.load(open(VPATH))
f = float(sys.argv[1]) * 1e6 if len(sys.argv) > 1 else 60e6
BURST_MS = 6.0
T = F.tasks_from_cost_table(spec, ct, f); V = F.ValueTable(T, vs); P = F.single_tile_platform()
tab = F.build_mode_table(T, V, P)
mt = {m: (a.levels, R.table_from_schedule(a.schedule, T, P), 80.0) for m, a in tab.items()}
seq = np.random.default_rng(1).choice(list(tab), size=20000, p=[vs["modes"][m]["prob"] for m in tab])
def miss_any(s):
    n = sum(v["n"] for v in s.values() if isinstance(v, dict)); return sum(v["miss"] * v["n"] for v in s.values() if isinstance(v, dict)) / n
def shed_any(s):
    n = sum(v["n"] for v in s.values() if isinstance(v, dict)); return sum(v["shed"] * v["n"] for v in s.values() if isinstance(v, dict)) / n
out = dict(taskset=TS, split_anytime=F.SPLIT_ANYTIME, f_mhz=f / 1e6, burst_ms=BURST_MS, levels={m: a.levels for m, a in tab.items()}, sim=[], firesim=[])
for hz in (0, 2.5, 5, 7.5, 10, 12.5, 15, 20, 25):
    row = dict(burst_hz=hz)
    for pol in ("overrun", "shed", "truncate"):
        vals = []
        for seed in range(5):
            s = R.simulate(T, mt, lambda t: seq[int(t // 80.0)], V, P, pol, n_hyper=1000,
                           overload=R.Overload(burst_rate_hz=hz, burst_ms=BURST_MS, jitter=0.02), seed=seed).summary()
            vals.append((s["value_frac"], miss_any(s), shed_any(s)))
        v = np.array(vals)
        row[pol] = dict(value_frac=float(v[:, 0].mean()), value_sd=float(v[:, 0].std()), miss_any=float(v[:, 1].mean()), shed_any=float(v[:, 2].mean()))
    out["sim"].append(row)
    print(hz, {p: (round(row[p]["value_frac"], 3), round(row[p]["miss_any"], 3), round(row[p]["shed_any"], 3)) for p in ("overrun", "shed", "truncate")})
for p in sorted(glob.glob("/scratch/dima/fidelity_sched/soc/fpga/runs/fidsched_*/summary.json")):
    d = json.load(open(p))
    row = dict(burst_hz=d["burst_hz"], tag=os.path.basename(os.path.dirname(p)))
    for pol, s in d["measured_summary"].items():
        row[pol] = s
    out["firesim"].append(row)
out["values"] = VPATH
json.dump(out, open(f"/scratch/dima/fidelity_sched/costs/policy_sweep{'' if TS == 'taskset_zephyr' else '_' + TS}{os.environ.get('OUT_SUFFIX', '')}.json", "w"), indent=1)
