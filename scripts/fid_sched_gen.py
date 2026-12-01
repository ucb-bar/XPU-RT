#!/usr/bin/env python3
"""Generate the fid_sched Zephyr walker header (mode table, WCETs, mode sequence, burst trace) for one validation
point, plus the host-side prediction (fidelity_runtime.simulate on the same trace, nominal costs).

  python3 scripts/fid_sched_gen.py --f-mhz 60 --nhp 60 --burst-hz 10 --burst-ms 6 --out <dir>
"""
import argparse, json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "xpu-rt"))
import fidelity as F, fidelity_runtime as R, fidelity_export as E

ap = argparse.ArgumentParser()
ap.add_argument("--cost-table", default="/scratch/dima/fidelity_sched/costs/cost_table.json")
ap.add_argument("--taskset", default=os.path.join(HERE, "..", "data", "fidelity_sched", "taskset_zephyr.json"))
ap.add_argument("--values", default=os.path.join(HERE, "..", "data", "fidelity_sched", "values_placeholder.json"))
ap.add_argument("--f-mhz", type=float, default=60)
ap.add_argument("--nhp", type=int, default=60)
ap.add_argument("--burst-hz", type=float, default=10)
ap.add_argument("--burst-ms", type=float, default=6)
ap.add_argument("--margin", type=float, default=1.1)
ap.add_argument("--seed", type=int, default=1)
ap.add_argument("--out", required=True)
ap.add_argument("--override", action="append", default=[],
                help="key=cycles, cost-table lookup key, e.g. 'det|w0.25_r160x128_b8|gemmini=610425' (in-app calibration)")
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
F.PLAN_MARGIN = a.margin
F.SPLIT_ANYTIME = False
ct = json.load(open(a.cost_table))
for ov in a.override:
    k, v = ov.rsplit("=", 1); assert k in ct["lookup"], k; ct["lookup"][k] = int(v)
spec = json.load(open(a.taskset)); vs = json.load(open(a.values))
f = a.f_mhz * 1e6
T = F.tasks_from_cost_table(spec, ct, f); V = F.ValueTable(T, vs); P = F.single_tile_platform()
tab = F.build_mode_table(T, V, P)
hp = E._hp(T)
rng = np.random.default_rng(a.seed)
modes = list(tab)
seq = list(rng.choice(modes, size=a.nhp, p=[vs["modes"][m]["prob"] for m in modes]))
bursts, t = [], 0.0
if a.burst_hz > 0:
    t = rng.exponential(1000.0 / a.burst_hz)
    while t < a.nhp * hp:
        bursts.append(round(t, 4)); t += rng.exponential(1000.0 / a.burst_hz)
lp = {"mpc": [int(l.name[2:]) for l in next(x for x in T if x.name == "mpc").levels]}
info = E.export_c(os.path.join(a.out, "ft_table.h"), T, tab, P, f, seq, bursts, a.burst_ms, wcet_margin=1.0, level_param=lp)
mt = {m: (al.levels, R.table_from_schedule(al.schedule, T, P), hp) for m, al in tab.items()}
pred = {}
for pol in ("overrun", "shed", "truncate"):
    ov = R.Overload(jitter=0.0)
    # same burst trace: feed it through a burst rate of 0 and inject explicitly
    st = R.simulate(T, mt, lambda tt: seq[int(tt // hp)], V, P, pol, n_hyper=a.nhp, overload=ov, bursts=bursts, burst_ms=a.burst_ms)
    pred[pol] = st.summary()
json.dump(dict(args=vars(a), modes=modes, levels={m: al.levels for m, al in tab.items()}, units=info["units"],
               seq=seq, bursts_ms=bursts, prediction=pred), open(os.path.join(a.out, "gen.json"), "w"), indent=1, default=str)
print("modes", {m: al.levels for m, al in tab.items()}, "bursts", len(bursts))
for pol, s in pred.items():
    print(pol, round(s["value_frac"], 3), {k: (round(v["miss"], 3), round(v["shed"], 3), round(v["degraded"], 3)) for k, v in s.items() if isinstance(v, dict)})
