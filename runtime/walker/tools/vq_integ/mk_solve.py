#!/usr/bin/env python3
"""vq-integ: profiles, groups and workloads for the perception-makespan solve (2026-12-02).

Objective: makespan of the perception DAG of one frame (DA-V2 + CLIPSeg -> ViPlanner, plus YOLOv8n) as a non-periodic
job set; the student (DiffuseLoco, ft3 2-pass) periodic at 50 Hz with D 20 ms must meet every deadline.
Profiles (PROFILE.json for xw_vq_devices.py gen): every number in-walker on the board with our own kernels; the source
of each (network, kind) is in "_src". Kinds without an optimised build of the network are not offered (listed in _src).

  mk_solve.py PROF_STU.json PROF_YOLO.json     -> solve/prof_<variant>.json, solve/groups.json, solve/wl_<variant>.json
"""
import os
STUDY_ROOT = os.environ.get("XPURT_STUDY_ROOT", os.path.expanduser("~/xpurt_studies"))  # study work folders, outside the repo
import json
import sys
W = f"{STUDY_ROOT}/vq_integ"
C = f"{STUDY_ROOT}/vq_concurrent/tabs"
ps = json.load(open(sys.argv[1]))      # {"H": {"1": [ms]}, "B": {...}, "L": {...}, "_src": ...} (released where it differs)
py = json.load(open(sys.argv[2]))      # {"G": {"1": [ms]}, "_src": ...}
PC = json.load(open(f"{C}/prof_all.json"))
GC = json.load(open(f"{C}/groups.json"))
g = lambda k: GC[k]["groups"] if isinstance(GC[k], dict) else GC[k]
groups = {"clip@H": {"groups": g("clip352")}, "clip160@H": {"groups": g("clip160")}, "da2@H": {"groups": g("da2_252")},
          "da2_210@H": {"groups": g("da2_210")}, "da2_154@H": {"groups": g("da2_154")}, "vipl@H": {"groups": g("vipl")},
          "yolo@H": {"groups": g("yolo")}, "yolo@G": {"groups": [[0, 152]]}, "loco@H": {"groups": [[0, 373]]},
          "loco": {"groups": [[0, 373]]}}
json.dump(groups, open(f"{W}/solve/groups.json", "w"), indent=1)
SRC_H = "in-walker op-range group profile, vq-concurrent (tabs/prof_all.json; chain table, NPU skel 2740ed4f = this build), back to back within the frame (the student keeps the NPU awake; Q351 early wakeup at gated releases)"
NOBUILD = "B/L/G not offered: no optimised CPU / GPU build of the forest_dog export (only our proxy exports: NEON int8 A12 138-307 ms B4, aocl fp16 386-690 ms isolated; both > the 100 ms frame)"


def prof(depth, seg):
    P = {
        "da2": {"H": {"1": PC[depth]}},
        "clipseg": {"H": {"1": PC[seg]}},
        "viplanner": {"H": {"1": PC["vipl"]}},
        "yolo": {"H": {"1": PC["yolo"]}, "G": py["G"]},
        "loco": {k: v for k, v in ps.items() if not k.startswith("_")},
    }
    P["_src"] = {"da2": {"H": SRC_H + f" [{depth}]", "other": NOBUILD},
                 "clipseg": {"H": SRC_H + f" [{seg}]", "other": NOBUILD},
                 "viplanner": {"H": SRC_H, "other": NOBUILD},
                 "yolo": {"H": SRC_H + " (the forest_dog 192x320 export, fdy2 W8A8 cnn plan)", "G": py["_src"],
                          "B/L": "not offered: no NEON build of the forest_dog 192x320 export (the A9 yolov8n NEON plan is our proxy export)"},
                 "loco": ps["_src"]}
    return P


def wl(yolo_periodic, comment):
    nets = {"da2": {"id": 0}, "clipseg": {"id": 1}, "viplanner": {"id": 2},
            "yolo": {"id": 3, "period": 100.0, "window_duration": 10.0, "num_instances": 1} if yolo_periodic else {"id": 3},
            "loco": {"id": 4, "period": 20.0, "window_duration": 20.0, "num_instances": 5}}
    return {"_comment": comment, "hyperperiod_ms": 100.0,
            "scheduler": {"random_seed": 42, "solver_verbosity": 1, "time_limit": 3600, "cpsat_time_limit": 3600.0,
                          "use_profiled": True, "prune_periodic": False, "restrict_makespan_to_nonperiodic": True,
                          "machine_combination_mode": "shard", "enable_impls": False, "enforce_same_processor_combinations": True},
            "networks": nets, "edges": [{"from": "da2", "to": "viplanner"}, {"from": "clipseg", "to": "viplanner"}]}


V = {"R0": ("da2_252", "clip352"), "R2": ("da2_252", "clip160"), "R3": ("da2_210", "clip160"), "R5": ("da2_154", "clip160")}
for v, (d, s) in V.items():
    json.dump(prof(d, s), open(f"{W}/solve/prof_{v}.json", "w"), indent=1)
C0 = ("vq-integ perception-makespan solve: one camera frame (DA-V2 + CLIPSeg -> ViPlanner, YOLOv8n) as a NON-periodic job set "
      "(objective: its makespan); the ft3 2-pass student periodic, 20 ms, D 20 ms, 5 instances per 100 ms (hard windows).")
json.dump(wl(False, C0 + " YOLOv8n non-periodic (in the makespan, no own deadline)."), open(f"{W}/solve/wl_np4.json", "w"), indent=1)
json.dump(wl(True, C0 + " YOLOv8n periodic 100 ms with its 10 ms deadline (not in the makespan)."), open(f"{W}/solve/wl_np3y.json", "w"), indent=1)
print({v: {n: {k: {w: round(sum(t), 3) for w, t in d.items()} for k, d in x.items()} for n, x in prof(*V[v]).items() if n != "_src"} for v in ("R0",)})
