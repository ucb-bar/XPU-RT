#!/usr/bin/env python3
"""vq-integ scenario 1 (hybrid locomotion, loco_hybrid MODES_V2) mode tables M0-M3 for the walker's mode run.

Mode table (ctrl/rbtrain/studies/loco_hybrid/modes.py MODES_V2; student = adopted ft3 2-pass at 50 Hz in every mode):
  M0 (M0_look)   student 50 Hz; map 5 Hz                                   H 200 ms
  M1 (M1_watch)  student 50 Hz; map 10 Hz; gmpc m1 N256 H25 D1 shadow 10 Hz  H 100 ms
  M2 (M2_mpc_lo) student 50 Hz; map 10 Hz; gmpc m2 N512 H25 D2 at 50 Hz      H 100 ms
  M3 (M3_mpc_hi) student 50 Hz; map 10 Hz; gmpc m3 N1024 H25 D4 at 25 Hz (40 ms plan latency)   H 200 ms
Deadlines = periods. Devices offered: student NPU; gmpc GPU or A78C x4 (NEON); map one A78C (hart 3) or GPU.
  mk_s1.py PROF.json    -> solve/s1_<mode>.json workloads + solve/prof_s1.json + solve/groups_s1.json"""
import os
STUDY_ROOT = os.environ.get("XPURT_STUDY_ROOT", os.path.expanduser("~/xpurt_studies"))  # study work folders, outside the repo
import json
import sys
W = f"{STUDY_ROOT}/vq_integ/solve"
P = json.load(open(sys.argv[1]))
MODES = {"M0": (200.0, None, None, 200.0), "M1": (100.0, "m1", 100.0, 100.0), "M2": (100.0, "m2", 20.0, 100.0),
         "M3": (200.0, "m3", 50.0, 100.0)}
groups = {"stu@H": {"groups": [[0, 373]]}, "map": {"groups": [[0, 1]]}, "map@G": {"groups": [[0, 1]]}}
for m in ("m1", "m2", "m3"):
    groups[m] = {"groups": [[0, 1]]}; groups[f"{m}@G"] = {"groups": [[0, 1]]}
json.dump(groups, open(f"{W}/groups_s1.json", "w"), indent=1)
for mode, (H, mpc, pm, pmap) in MODES.items():
    nets = {"stu": {"id": 0, "period": 20.0, "window_duration": 20.0},
            "map": {"id": 1, "period": pmap, "window_duration": pmap}}
    prof = {"stu": P["stu"], "map": P["map"]}
    if mpc:
        nets["mpc"] = {"id": 2, "period": pm, "window_duration": pm}
        prof["mpc"] = P[mpc]
    prof["_src"] = P["_src"]
    wl = {"_comment": f"vq-integ scenario 1 mode {mode} (MODES_V2)", "hyperperiod_ms": H,
          "scheduler": {"random_seed": 42, "solver_verbosity": 1, "time_limit": 600, "cpsat_time_limit": 600.0, "use_profiled": True,
                        "prune_periodic": False, "restrict_makespan_to_nonperiodic": False, "machine_combination_mode": "shard",
                        "enable_impls": False, "enforce_same_processor_combinations": True},
          "networks": nets, "edges": []}
    json.dump(wl, open(f"{W}/s1_{mode}.json", "w"), indent=1)
    json.dump(prof, open(f"{W}/prof_s1_{mode}.json", "w"), indent=1)
    print(mode, {k: list(v) for k, v in prof.items() if k != "_src"})
