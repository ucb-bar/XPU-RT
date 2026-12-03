#!/usr/bin/env python3
"""loco-compound (2026-12-02, PRELIMINARY): profiles, groups and workloads (with the compound fidelity ladder) of the per-mode
CP-SAT solves of the compound legged-robot scenario on the VENTUNO Q.

Modes (one 100 ms frame as written; perception = depth + segmentation -> ViPlanner, non-periodic, makespan objective; the
rest periodic with hard windows, as vq-rt-gantt / vq-power-budget):
  E  easy trail:   student 50 Hz (NPU), map 10 Hz (A55), VAD 40 Hz (A55), navigation R0 10 Hz (DA-V2 252x448 + CLIPSeg@352
                   -> ViPlanner, NPU)
  V  vegetation:   E + support net DINOv2-S (sups2_224x308, NPU) once per frame (10 Hz)
  X  compound:     V + sampling MPC v4m3 split (GPU + A78C x4) 50 Hz  (= vq-rt-gantt's V and G at once)
  X+C (command on X frames) is a host composite (compound.py), not a CP-SAT mode.
Fidelity ladder (scheduler.fidelity_ladder, xpu-rt/util_cap.py semantics: alternatives in order after the spec as written;
the first within the cap (and the power budget, if any) is the plan). Order as Q571 (support rate, then navigation rung,
then navigation rate) with the MPC form first where an MPC runs (Q575: split -> GPU-only, same 6 / 6 board-in-the-loop
success):
  E: R2 -> R3 -> R5 -> R5 5 Hz
  V: support 5 Hz -> support 2 Hz -> R2 + S2 -> R3 + S2 -> R5 + S2 -> R5 5 Hz + S2 -> R5 5 Hz, no support
  X: MPC GPU -> + S5 -> + S2 -> + R2 S2 -> + R3 S2 -> + R5 S2 -> + R5 5 Hz S2 -> + R5 5 Hz, no support
Profiles (sources in prof_<M>.json "_src"):
  in-walker group medians of vq-rt-gantt p12 (walker g1, 10 epochs after 2 warm) for DA-V2 252 / 154, CLIPSeg@160,
  ViPlanner, support net, map, VAD, parser, ASR; CLIPSeg@352 (R0 segmentation) = in-walker group medians of the
  vq-rt-gantt-hs h02 gate run (walker g2, the parser arenas loaded beside it, arbiter 1a78f1); student = the perceptive
  dg5 ft3 2-pass plan 7a130e09 (vq-stairs-port C759): gantt p12 blind-ft3 in-walker 0.84 ms x the j07 in-walker ratio
  perceptive / blind 0.701 / 0.697; R3 depth ESTIMATE as vq-power-budget; MPC split p99 10.28 ms (vq-integ2), MPC GPU
  p50 17.3 ms (vq-integ2 BIL keep-warm).
  mk_solve.py OUT"""
import json, os, sys

OUT = sys.argv[1]
GW = "/scratch2/dima/vq_rt_gantt"
P = json.load(open(f"{GW}/results/prof_groups_p12.json"))
HS = json.load(open(f"{GW}/hs/results/prof_hs.json"))
HSG = json.load(open(f"{GW}/hs/tabs/groups.json"))
G = json.load(open(f"{GW}/solve/groups.json"))
R3 = 14.914 / 21.358
PST = 0.701 / 0.697
assert len(HSG["clip"]) == len(HS["clip"]) == 31
G.update({"da2m@H": G["da2@H"], "v4m3@G": {"groups": [[0, 1]]}, "clip@H": {"groups": HSG["clip"]}})
os.makedirs(OUT, exist_ok=True)
json.dump(G, open(f"{OUT}/groups.json", "w"), indent=1)
SRC = "in-walker p12 (vq-rt-gantt g1 build, vq-lang skel a66c3aaf; back to back, 10 epochs after 2 warm, median per group)"
prof_all = {
    "stu": {"H": {"1": [round(P["stu"][0] * PST, 4)]}}, "da2": {"H": {"1": P["da2"]}}, "da2s": {"H": {"1": P["da2s"]}},
    "da2m": {"H": {"1": [round(x * R3, 4) for x in P["da2"]]}},
    "clip": {"H": {"1": HS["clip"]}}, "clips": {"H": {"1": P["clips"]}}, "vipl": {"H": {"1": P["vipl"]}},
    "sup": {"H": {"1": P["sup"]}}, "map": {"L": {"1": P["map"]}}, "vad": {"L": {"1": P["vad"]}},
    "mpc": {"S": {"5": [10.28]}}, "mpcg": {"G": {"1": [17.3]}},
}
SRCS = {k: SRC for k in prof_all}
SRCS["stu"] = ("perceptive DiffuseLoco dg5 ft3 2-pass (plan 7a130e09, vq-stairs-port C759): vq-rt-gantt p12 in-walker blind ft3 "
               "0.84 ms x vq-stairs-port j07 in-walker exec p50 ratio pst / bst 0.701 / 0.697")
SRCS["clip"] = ("CLIPSeg@352 p5 (R0 segmentation): in-walker group medians of the vq-rt-gantt-hs h02 gate run (walker g2, epochs "
                "2-11, FIFO 20, the parser q0 / head arenas co-loaded; arbiter 1a78f1); hard-smoke R0_S in-walker 31.80 ms agrees")
SRCS["da2m"] = "ESTIMATE: DA-V2 252 in-walker groups x 14.914 / 21.358 (vq-light-percep htp run burst ratio 210x378 / 252x448)"
SRCS["mpc"] = "vq-integ2 in-walker split v4m3@S p99 at 20 ms with the 3 ms team prewake (c07, i7), S = GPU + A78C x4"
SRCS["mpcg"] = "vq-integ2 BIL v4m3 GPU form with keep-warm 30: plan latency p50 17.2-17.3 ms (p99 18.5-18.9; C690 rerun)"
SRCS["map"] = SRC + "; offered on the A55 only (the A78C x4 stay free for the split MPC and the ASR)"
NP = {}
PER = lambda T: {"period": T, "window_duration": T}
PERIOD = {"stu": 20.0, "map": 100.0, "vad": 25.0, "mpc": 20.0, "mpcg": 20.0}
PERC = ("da2", "clip", "vipl")


def step(name, H=None, perc_period=None, rung=None, sup=None, mpc=None):
    """rung: None (R0), 'R2' (CLIPSeg@160), 'R3' (DA-V2 210x378 + CLIPSeg@160), 'R5' (DA-V2 154x266 + CLIPSeg@160)"""
    s = {"name": name, "networks": {}, "nodes": {}}
    if H:
        s["hyperperiod_ms"] = H
    if perc_period:
        for n in PERC:
            s["networks"].setdefault(n, {})["period"] = perc_period
    if rung:
        s["networks"].setdefault("clip", {})["as"] = "clips"
        s["nodes"]["clips"] = "clips"
        d = {"R3": "da2m", "R5": "da2s"}.get(rung)
        if d:
            s["networks"].setdefault("da2", {})["as"] = d
            s["nodes"][d] = d
    if sup is not None:
        s["networks"]["sup"] = None if sup == "drop" else {"period": sup}
    if mpc:
        s["networks"]["mpc"] = {"as": "mpcg"}
        s["nodes"]["mpcg"] = "v4m3@G"
    return s


LADDERS = {
    "E": [step("R2", rung="R2"), step("R3", rung="R3"), step("R5", rung="R5"), step("R5 5 Hz", H=200.0, rung="R5")],
    "V": [step("support 5 Hz", H=200.0, perc_period=100.0, sup=200.0),
          step("support 2 Hz", H=500.0, perc_period=100.0, sup=500.0),
          step("R2 + support 2 Hz", H=500.0, perc_period=100.0, sup=500.0, rung="R2"),
          step("R3 + support 2 Hz", H=500.0, perc_period=100.0, sup=500.0, rung="R3"),
          step("R5 + support 2 Hz", H=500.0, perc_period=100.0, sup=500.0, rung="R5"),
          step("R5 5 Hz + support 2 Hz", H=1000.0, perc_period=200.0, sup=500.0, rung="R5"),
          step("R5 5 Hz, no support", H=200.0, sup="drop", rung="R5")],
    "X": [step("MPC GPU", mpc=True),
          step("MPC GPU + support 5 Hz", H=200.0, perc_period=100.0, sup=200.0, mpc=True),
          step("MPC GPU + support 2 Hz", H=500.0, perc_period=100.0, sup=500.0, mpc=True),
          step("MPC GPU + R2 + support 2 Hz", H=500.0, perc_period=100.0, sup=500.0, rung="R2", mpc=True),
          step("MPC GPU + R3 + support 2 Hz", H=500.0, perc_period=100.0, sup=500.0, rung="R3", mpc=True),
          step("MPC GPU + R5 + support 2 Hz", H=500.0, perc_period=100.0, sup=500.0, rung="R5", mpc=True),
          step("MPC GPU + R5 5 Hz + support 2 Hz", H=1000.0, perc_period=200.0, sup=500.0, rung="R5", mpc=True),
          step("MPC GPU + R5 5 Hz, no support", H=200.0, sup="drop", rung="R5", mpc=True)],
}
MODES = {
    "E": ["stu", "map", "vad", "da2", "clip", "vipl"],
    "V": ["stu", "map", "vad", "da2", "clip", "vipl", "sup"],
    "X": ["stu", "map", "vad", "da2", "clip", "vipl", "sup", "mpc"],
}
EDGES = [("da2", "vipl"), ("clip", "vipl")]
EXTRA = {"E": ["da2m", "da2s", "clips"], "V": ["da2m", "da2s", "clips"], "X": ["da2m", "da2s", "clips", "mpcg"]}
for m, nets in MODES.items():
    prof = {n: prof_all[n] for n in nets + EXTRA[m]}
    prof["_src"] = {n: SRCS[n] for n in nets + EXTRA[m]}
    json.dump(prof, open(f"{OUT}/prof_{m}.json", "w"), indent=1)
    wl = {"_comment": f"loco-compound mode {m} (PRELIMINARY): perception frame non-periodic (makespan objective), the rest periodic "
                      f"with hard windows; compound fidelity ladder (mk_solve.py)",
          "hyperperiod_ms": 100.0,
          "scheduler": {"random_seed": 42, "solver_verbosity": 1, "time_limit": 900, "cpsat_time_limit": 900.0, "use_profiled": True,
                        "prune_periodic": False, "restrict_makespan_to_nonperiodic": True, "machine_combination_mode": "shard",
                        "enable_impls": False, "enforce_same_processor_combinations": True,
                        "fidelity_ladder": LADDERS[m]},
          "networks": {n: dict(id=i, **(PER(PERIOD[n]) if n in PERIOD else NP)) for i, n in enumerate(nets)},
          "edges": [{"from": a, "to": b} for a, b in EDGES]}
    json.dump(wl, open(f"{OUT}/wl_{m}.json", "w"), indent=1)
print("ok", list(MODES))
