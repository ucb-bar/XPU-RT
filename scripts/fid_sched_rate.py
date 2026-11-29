#!/usr/bin/env python3
"""Per-mode detector (width, period | skip) in the XPU-RT mode table, two objectives (PREDECLARE_rate_modes.md).

  python3 scripts/fid_sched_rate.py /scratch/dima/fidelity_sched/results/values_rate/rate_surface.json
  -> /scratch/dima/fidelity_sched/costs/rate_mode_study.json

Each option builds the taskset_chain task set with det/decode/pnp period (and deadline) scaled and the detector width
fixed (MPC at its mandatory level), schedules the hyperperiod with fidelity.schedule (XPU-RT list scheduler) and records
feasibility + lane utilisation. Expected success E[S] = S_full - sum_m L_m(option_m) from the closed-loop mode-local
surface. Width levels 1/2/3 = w 0.5/0.75/1.0 (sim c8/c12/c16; costs from the cost table's width keys).
"""
import itertools, json, math, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "xpu-rt"))
import fidelity as F

SURF = json.load(open(sys.argv[1]))
ct = json.load(open("/scratch/dima/fidelity_sched/costs/cost_table.json"))
spec = json.load(open(os.path.join(HERE, "..", "data/fidelity_sched/taskset_chain.json")))
W = {1: "c8_int8", 2: "c12_int8", 3: "c16_int8"}
PER = {1: 2, 2: 4, 4: 8}                    # period multiplier -> sim steps (20 ms)
CHAIN = ("det", "decode", "pnp")
W_BG, F_MAX = 0.10, 0.40                    # declared background task


def options():
    for w in (1, 2, 3):
        for m in (1, 2, 4):
            yield (w, m)
    yield "skip"


def build(f_hz, opt):
    T = F.tasks_from_cost_table(spec, ct, f_hz)
    if opt == "skip":
        return F.rate_option_tasks(T, CHAIN, skip=True, fixed={"mpc": 0})
    return F.rate_option_tasks(T, CHAIN, period_mult=opt[1], det_level=opt[0], fixed={"mpc": 0})


def loss(mode, opt):
    if opt == (3, 1):
        return 0.0
    key = "skip" if opt == "skip" else f"{W[opt[0]]}@{PER[opt[1]]}"
    return SURF["loss"][mode][key]["loss"]


def study(f_mhz):
    P = F.single_tile_platform()
    sched = {}
    for opt in options():
        s = F.schedule(build(f_mhz * 1e6, opt), {}, P)
        sched[opt] = dict(feasible=bool(s.feasible), util=float(s.lane_util["h0"]), lateness=float(s.lateness))
    feas = [o for o in sched if sched[o]["feasible"]]
    modes = list(SURF["mode_prob"]); pm = SURF["mode_prob"]; S0 = SURF["success_full"]
    ES = lambda tab: S0 - sum(loss(m, tab[m]) for m in modes)                       # noqa: E731
    U = lambda tab: sum(pm[m] * sched[tab[m]]["util"] for m in modes)               # noqa: E731
    vbg = lambda f: math.sqrt(max(0.0, min(f, F_MAX)) / F_MAX)                       # noqa: E731
    statics = [{m: o for m in modes} for o in feas]
    tables = [dict(zip(modes, c)) for c in itertools.product(feas, repeat=len(modes))]
    rec = lambda tab: dict(options={m: str(tab[m]) for m in modes}, E_success=ES(tab), util=U(tab),  # noqa: E731
                           free=1 - U(tab), total_b=ES(tab) + W_BG * vbg(1 - U(tab)))
    if not feas:
        return dict(f_mhz=f_mhz, feasible_options=0, sched={str(k): v for k, v in sched.items()})
    best_s = max(statics, key=lambda t: (round(ES(t), 6), -U(t)))
    target = ES(best_s)
    a_static = min([t for t in statics if ES(t) >= target - 1e-9], key=U)
    a_table = min([t for t in tables if ES(t) >= target - 1e-9], key=U)
    b_static = max(statics, key=lambda t: ES(t) + W_BG * vbg(1 - U(t)))
    b_table = max(tables, key=lambda t: ES(t) + W_BG * vbg(1 - U(t)))
    # frontier: min utilisation per achievable E[S] level
    def frontier(cands):
        pts = sorted(((U(t), ES(t)) for t in cands))
        out, best = [], -1
        for u, e in pts:
            if e > best + 1e-9:
                out.append((u, e)); best = e
        return out
    return dict(f_mhz=f_mhz, sched={str(k): v for k, v in sched.items()}, target_E_success=target,
                a=dict(static=rec(a_static), table=rec(a_table), util_saving=U(a_static) - U(a_table)),
                b=dict(static=rec(b_static), table=rec(b_table), gain=(ES(b_table) + W_BG * vbg(1 - U(b_table))) - (ES(b_static) + W_BG * vbg(1 - U(b_static)))),
                frontier_static=frontier(statics), frontier_table=frontier(tables))


out = dict(surface=sys.argv[1], declared="data/fidelity_sched/PREDECLARE_rate_modes.md", background=dict(w_bg=W_BG, f_max=F_MAX),
           width_map=W, rows=[study(f) for f in (80, 100)])
json.dump(out, open("/scratch/dima/fidelity_sched/costs/rate_mode_study.json", "w"), indent=1)
for r in out["rows"]:
    if "a" not in r:
        print(r["f_mhz"], "no feasible option"); continue
    print(f"{r['f_mhz']} MHz  target E[S] {r['target_E_success']:.3f}")
    print("  (a) static", r["a"]["static"]["options"], f"util {r['a']['static']['util']:.3f}", "| table", r["a"]["table"]["options"],
          f"util {r['a']['table']['util']:.3f}  saving {r['a']['util_saving']:.3f}")
    print("  (b) static", r["b"]["static"]["options"], f"E[S] {r['b']['static']['E_success']:.3f} free {r['b']['static']['free']:.2f} total {r['b']['static']['total_b']:.4f}",
          "| table", r["b"]["table"]["options"], f"E[S] {r['b']['table']['E_success']:.3f} free {r['b']['table']['free']:.2f} total {r['b']['table']['total_b']:.4f}  gain {r['b']['gain']:.4f}")
