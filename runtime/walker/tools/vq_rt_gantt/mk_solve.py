#!/usr/bin/env python3
"""vq-rt-gantt: profiles, groups and workloads of the per-mode CP-SAT solves (XPU-RT run_xpurt_schedule.py via solve.sh,
combined_devices incl. the split device S).

Every mode is one 100 ms frame: the camera-frame perception (depth + CLIPSeg -> ViPlanner, plus the support net in the
vegetation mode) as a NON-periodic job set whose makespan is the objective (vq-integ's perception-makespan form); the
student (20 ms, D 20), the map (100 ms on an A55), the VAD (25 ms on an A55) and in the gap mode the split MPC (20 ms, D 20)
periodic with hard windows. Modes: E2 (easy, R2), E5 (light rung R5: DA-V2 154x266), V (E2 + support net), G (E2 + MPC).
Profiles: in-walker medians of p12 (this build, back to back, groups as their own htp ranges); the split MPC = vq-integ2's
in-walker p99 at the mode rate (10.28 ms, binary i7, unchanged libgmpc)."""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import W  # noqa: E402

P = json.load(open(f"{W}/results/prof_groups_p12.json"))
G = json.load(open(f"{W}/tabs/groups_rt.json"))
G.update({"map": {"groups": [[0, 1]]}, "vad": {"groups": [[0, 1]]}, "v4m3@S": {"groups": [[0, 1]]}})
os.makedirs(f"{W}/solve", exist_ok=True)
json.dump(G, open(f"{W}/solve/groups.json", "w"), indent=1)
SRC = "in-walker p12 (vq-rt-gantt g1 build, vq-lang skel a66c3aaf; back to back, 10 epochs after 2 warm, median per group)"
prof_all = {
    "stu": {"H": {"1": P["stu"]}}, "da2": {"H": {"1": P["da2"]}}, "da2s": {"H": {"1": P["da2s"]}},
    "clips": {"H": {"1": P["clips"]}}, "vipl": {"H": {"1": P["vipl"]}}, "sup": {"H": {"1": P["sup"]}},
    "map": {"L": {"1": P["map"]}}, "vad": {"L": {"1": P["vad"]}},
    "mpc": {"S": {"5": [10.28]}},
}
SRCS = {k: SRC for k in prof_all}
SRCS["mpc"] = "vq-integ2 in-walker split v4m3@S p99 at 20 ms with the 3 ms team prewake (c07, i7; libgmpc unchanged), S = GPU + A78C x4"
SRCS["map"] = SRC + "; offered on the A55 only (the A78C x4 stay free for the split MPC and the ASR)"
NP = {}                      # non-periodic: one job per 100 ms frame, in the makespan
PER = lambda T: {"period": T, "window_duration": T}
MODES = {
    "E2": (["stu", "map", "vad", "da2", "clips", "vipl"], [("da2", "vipl"), ("clips", "vipl")]),
    "E5": (["stu", "map", "vad", "da2s", "clips", "vipl"], [("da2s", "vipl"), ("clips", "vipl")]),
    "V": (["stu", "map", "vad", "da2", "clips", "vipl", "sup"], [("da2", "vipl"), ("clips", "vipl")]),
    "G": (["stu", "map", "vad", "da2", "clips", "vipl", "mpc"], [("da2", "vipl"), ("clips", "vipl")]),
}
PERIOD = {"stu": 20.0, "map": 100.0, "vad": 25.0, "mpc": 20.0}
for m, (nets, edges) in MODES.items():
    prof = {n: prof_all[n] for n in nets}
    prof["_src"] = {n: SRCS[n] for n in nets}
    json.dump(prof, open(f"{W}/solve/prof_{m}.json", "w"), indent=1)
    wl = {"_comment": f"vq-rt-gantt mode {m}: perception frame non-periodic (makespan objective), the rest periodic with hard windows",
          "hyperperiod_ms": 100.0,
          "scheduler": {"random_seed": 42, "solver_verbosity": 1, "time_limit": 900, "cpsat_time_limit": 900.0, "use_profiled": True,
                        "prune_periodic": False, "restrict_makespan_to_nonperiodic": True, "machine_combination_mode": "shard",
                        "enable_impls": False, "enforce_same_processor_combinations": True},
          "networks": {n: dict(id=i, **(PER(PERIOD[n]) if n in PERIOD else NP)) for i, n in enumerate(nets)},
          "edges": [{"from": a, "to": b} for a, b in edges]}
    json.dump(wl, open(f"{W}/solve/wl_{m}.json", "w"), indent=1)
print("ok", list(MODES))
