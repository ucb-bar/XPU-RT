#!/usr/bin/env python3
"""vq-power-budget (2026-12-02): profiles, groups and workloads (with the power fidelity ladders) of the per-mode solves of
the combined VENTUNO Q workload (the vq-rt-gantt scenario: easy trail E, vegetation V, gap G; the command C is a composite,
gen_tables.py).

Modes as vq-rt-gantt (one 100 ms frame as written: perception R2 = DA-V2 252x448 + CLIPSeg@160 -> ViPlanner, non-periodic,
makespan objective; student 20 ms, map 100 ms on an A55, VAD 25 ms on an A55 periodic with hard windows; V + support net
DINOv2-S once per frame; G + sampling MPC v4m3 split (GPU + A78C x4) at 20 ms).
Fidelity ladder (scheduler.fidelity_ladder, xpu-rt/util_cap.py semantics: alternatives tried in order after the spec as
written; the first within the utilisation cap and the power budget is the plan):
  E: R3 (DA-V2 210x378) -> R5 (DA-V2 154x266) -> R5 at 5 Hz (200 ms plan)
  V: support 5 Hz -> support 2 Hz -> + R3 -> + R5 -> R5 at 5 Hz + support 2 Hz -> no support, R5 at 5 Hz
  G: MPC on the GPU (v4m3@G) -> + R3 -> + R5 -> + R5 at 5 Hz
  (support rate, then rung, then navigation rate, as the hard-smoke cap ladder; the MPC form first in G: same success,
   lower power.)
Profiles: in-walker medians of vq-rt-gantt p12; R3 depth = the DA-V2 252 groups x 14.914 / 21.358 (htp run burst ratio,
vq-light-percep; ESTIMATE until profiled in the walker); MPC split = vq-integ2 in-walker p99 10.28 ms; MPC GPU =
vq-integ2 BIL v4m3 GPU with keep-warm p99 18.9 ms.
  mk_solve.py OUT"""
import json, os, sys

OUT = sys.argv[1]
GW = "/scratch2/dima/vq_rt_gantt"
P = json.load(open(f"{GW}/results/prof_groups_p12.json"))
G = json.load(open(f"{GW}/solve/groups.json"))
R3 = 14.914 / 21.358
G.update({"da2m@H": G["da2@H"], "v4m3@G": {"groups": [[0, 1]]}})
os.makedirs(OUT, exist_ok=True)
json.dump(G, open(f"{OUT}/groups.json", "w"), indent=1)
SRC = "in-walker p12 (vq-rt-gantt g1 build, vq-lang skel a66c3aaf; back to back, 10 epochs after 2 warm, median per group)"
prof_all = {
    "stu": {"H": {"1": P["stu"]}}, "da2": {"H": {"1": P["da2"]}}, "da2s": {"H": {"1": P["da2s"]}},
    "da2m": {"H": {"1": [round(x * R3, 4) for x in P["da2"]]}},
    "clips": {"H": {"1": P["clips"]}}, "vipl": {"H": {"1": P["vipl"]}}, "sup": {"H": {"1": P["sup"]}},
    "map": {"L": {"1": P["map"]}}, "vad": {"L": {"1": P["vad"]}},
    "mpc": {"S": {"5": [10.28]}}, "mpcg": {"G": {"1": [17.3]}},
}
SRCS = {k: SRC for k in prof_all}
SRCS["da2m"] = "ESTIMATE: DA-V2 252 in-walker groups x 14.914 / 21.358 (vq-light-percep htp run burst ratio 210x378 / 252x448)"
SRCS["mpc"] = "vq-integ2 in-walker split v4m3@S p99 at 20 ms with the 3 ms team prewake (c07, i7), S = GPU + A78C x4"
SRCS["mpcg"] = "vq-integ2 BIL v4m3 GPU form with keep-warm 30: plan latency p50 17.2-17.3 ms (p99 18.5-18.9; C690 rerun); p50 as vq-integ2 offered the G form (the p99 alone is over the 0.91 GPU cap)"
SRCS["map"] = SRC + "; offered on the A55 only (the A78C x4 stay free for the split MPC and the ASR)"
NP = {}
PER = lambda T: {"period": T, "window_duration": T}
PERIOD = {"stu": 20.0, "map": 100.0, "vad": 25.0, "mpc": 20.0, "mpcg": 20.0}
PERC = ("da2", "clips", "vipl")


def step(name, H=None, perc_period=None, rung=None, sup=None, mpc=None, nodes=None):
    s = {"name": name, "networks": {}}
    if H:
        s["hyperperiod_ms"] = H
    if perc_period:
        for n in PERC:
            s["networks"].setdefault(n, {})["period"] = perc_period
    if rung:
        s["networks"].setdefault("da2", {})["as"] = rung
    if sup is not None:
        s["networks"]["sup"] = None if sup == "drop" else {"period": sup}
    if mpc:
        s["networks"]["mpc"] = {"as": mpc}
    s["nodes"] = nodes or {}
    return s


NODEMAP = {"da2m": "da2m", "da2s": "da2s", "mpcg": "v4m3@G"}
LADDERS = {
    "E": [step("R3", rung="da2m", nodes={"da2m": "da2m"}), step("R5", rung="da2s", nodes={"da2s": "da2s"}),
          step("R5 5 Hz", H=200.0, rung="da2s", nodes={"da2s": "da2s"})],
    "V": [step("support 5 Hz", H=200.0, perc_period=100.0, sup=200.0),
          step("support 2 Hz", H=500.0, perc_period=100.0, sup=500.0),
          step("R3 + support 2 Hz", H=500.0, perc_period=100.0, sup=500.0, rung="da2m", nodes={"da2m": "da2m"}),
          step("R5 + support 2 Hz", H=500.0, perc_period=100.0, sup=500.0, rung="da2s", nodes={"da2s": "da2s"}),
          step("R5 5 Hz + support 2 Hz", H=1000.0, perc_period=200.0, sup=500.0, rung="da2s", nodes={"da2s": "da2s"}),
          step("R5 5 Hz, no support", H=200.0, sup="drop", rung="da2s", nodes={"da2s": "da2s"})],
    "G": [dict(step("MPC GPU", mpc="mpcg", nodes={"mpcg": "v4m3@G"}), same_fidelity=True),   # placement only (power-pareto)
          step("MPC GPU + R3", mpc="mpcg", rung="da2m", nodes={"mpcg": "v4m3@G", "da2m": "da2m"}),
          step("MPC GPU + R5", mpc="mpcg", rung="da2s", nodes={"mpcg": "v4m3@G", "da2s": "da2s"}),
          step("MPC GPU + R5 5 Hz", H=200.0, mpc="mpcg", rung="da2s", nodes={"mpcg": "v4m3@G", "da2s": "da2s"})],
}
MODES = {
    "E": ["stu", "map", "vad", "da2", "clips", "vipl"],
    "V": ["stu", "map", "vad", "da2", "clips", "vipl", "sup"],
    "G": ["stu", "map", "vad", "da2", "clips", "vipl", "mpc"],
}
EDGES = [("da2", "vipl"), ("clips", "vipl")]
# every network a ladder step can rename into must be in the gen tree (offered profile)
EXTRA = {"E": ["da2m", "da2s"], "V": ["da2m", "da2s"], "G": ["da2m", "da2s", "mpcg"]}
for m, nets in MODES.items():
    prof = {n: prof_all[n] for n in nets + EXTRA[m]}
    prof["_src"] = {n: SRCS[n] for n in nets + EXTRA[m]}
    json.dump(prof, open(f"{OUT}/prof_{m}.json", "w"), indent=1)
    wl = {"_comment": f"vq-power-budget mode {m}: as vq-rt-gantt (perception frame non-periodic, makespan objective; the rest "
                      f"periodic with hard windows) + the power fidelity ladder",
          "hyperperiod_ms": 100.0,
          "scheduler": {"random_seed": 42, "solver_verbosity": 1, "time_limit": 900, "cpsat_time_limit": 900.0, "use_profiled": True,
                        "prune_periodic": False, "restrict_makespan_to_nonperiodic": True, "machine_combination_mode": "shard",
                        "enable_impls": False, "enforce_same_processor_combinations": True,
                        "fidelity_ladder": LADDERS[m]},
          "networks": {n: dict(id=i, **(PER(PERIOD[n]) if n in PERIOD else NP)) for i, n in enumerate(nets)},
          "edges": [{"from": a, "to": b} for a, b in EDGES]}
    json.dump(wl, open(f"{OUT}/wl_{m}.json", "w"), indent=1)
print("ok", list(MODES))
