#!/usr/bin/env python3
"""case-tables (2026-12-03, PRELIMINARY): profiles and one as-written workload spec per board-mode configuration of the
quadruped case study (/scratch2/dima/case_study, PREDECLARE.md sections 3-4) on the VENTUNO Q.

A configuration is MODE_RUNG_NAV_SUP, e.g. X_R3_25_15:
  E  trail:        student 50 Hz (NPU), EMC map 10 Hz (A55), VAD 40 Hz (A55), navigation chain at RUNG and NAV Hz
                   (DA-V2 + CLIPSeg@160 -> ViPlanner, NPU; R2 DA-V2 252x448, R3 210x378, R5 154x266)
  V  vegetation:   E + support net DINOv2-S (supf_s_224x308, the trained 9-layout decoder; NPU) at SUP Hz
  G  MPC:          E + sampling MPC v4m3 split (GPU + A78C x4) 50 Hz
  X  both:         V + split MPC
Every network periodic with hard windows (deadline = period), hyperperiod 200 ms (400 ms when SUP = 2.5 Hz: the
util_cap ladder step cannot change the hyperperiod, so each ladder entry is its own as-written spec; the ladder walk
itself is in gen_plan_case.py, in util_cap.vq_nav_ladder order with the util_cap lower-bound screen, as
run_xpurt_schedule.py --util-cap walks a spec's fidelity_ladder).
Profiles (in-walker medians per op-range group): DA-V2 252 / 154, CLIPSeg@160, ViPlanner, support net supf_s = the
vq-rt-gantt-hs h04 gate run on the Q566 walker (prof_hs.json); DA-V2 210x378 (R3) = vq-rt-gantt-hs g12 in-walker
(prof_r3.json); student = the perceptive dg5 ft3 2-pass (hs h04 student 0.86 ms x vq-stairs-port pst / bst 0.701 / 0.697;
the loco-fast scan student's ONNX graph is identical to dg5 ft3, cost_check_scan.json); map / VAD = vq-rt-gantt p12; MPC
split p99 10.28 ms (vq-integ2), GPU p50 17.3 ms (vq-integ2 BIL keep-warm).
  mk_solve_case.py OUT CFG [CFG ...]   -> OUT/prof_CFG.json, OUT/wl_CFG.json, OUT/groups.json"""
import json, os, sys

GW = "/scratch2/dima/vq_rt_gantt"
P12 = json.load(open(f"{GW}/results/prof_groups_p12.json"))
HS = json.load(open(f"{GW}/hs/results/prof_hs.json"))
HSG = json.load(open(f"{GW}/hs/tabs/groups.json"))
R3P = json.load(open(f"{GW}/hs/results/prof_r3.json"))
G0 = json.load(open(f"{GW}/solve/groups.json"))
PST = 0.701 / 0.697
assert len(HSG["sup"]) == len(HS["sup"]) == 10 and len(R3P["da2m"]) == len(G0["da2@H"]["groups"]) == 21


def groups():
    G = dict(G0)
    G.update({"da2m@H": G0["da2@H"], "v4m3@G": {"groups": [[0, 1]]}, "sup@H": {"groups": HSG["sup"]},
              "da2s@H": {"groups": HSG["da2s"]}, "clips@H": {"groups": HSG["clips"]}, "vipl@H": {"groups": HSG["vipl"]},
              "da2@H": {"groups": HSG["da2"]}})
    return G


H04 = "vq-rt-gantt-hs h04 gate run, Q566 walker xw_interp_vqa9_cs (arbiter c14542): in-walker median per op-range group"
PROF = {
    "stu": ({"H": {"1": [round(HS["stu"][0] * PST, 4)]}}, "perceptive dg5 ft3 2-pass: h04 in-walker student 0.86 ms x vq-stairs-port "
            "j07 pst / bst 0.701 / 0.697 (loco-fast scan_dg5ft3 ONNX graph identical to dg5 ft3: same NPU cost)"),
    "da2": ({"H": {"1": HS["da2"]}}, H04), "da2s": ({"H": {"1": HS["da2s"]}}, H04),
    "da2m": ({"H": {"1": R3P["da2m"]}}, "vq-rt-gantt-hs g12 in-walker DA-V2 210x378 (R3), groups as DA-V2 252"),
    "clips": ({"H": {"1": HS["clips"]}}, H04), "vipl": ({"H": {"1": HS["vipl"]}}, H04),
    "sup": ({"H": {"1": HS["sup"]}}, H04 + "; supf_s_224x308 (DINOv2-S, 9-layout decoder) incl. its CPU-fallback group"),
    "map": ({"L": {"1": P12["map"]}}, "vq-rt-gantt p12 in-walker; A55 only"), "vad": ({"L": {"1": P12["vad"]}}, "vq-rt-gantt p12 in-walker; A55"),
    "mpc": ({"S": {"5": [10.28]}}, "vq-integ2 in-walker split v4m3@S p99 (GPU + A78C x4)"),
    "mpcg": ({"G": {"1": [17.3]}}, "vq-integ2 BIL v4m3 GPU form keep-warm p50"),
}
DEPTH = {"R2": "da2", "R3": "da2m", "R5": "da2s"}


def parse(cfg):
    m, r, f, s = cfg.split("_")
    return m, r, int(f), float(s)


def name(m, r, f, s):
    return f"{m}_{r}_{int(f)}_{('%g' % s).replace('.', 'p')}"


def write(out, cfg):
    m, r, f, s = parse(cfg.replace("p", "."))
    H = 400.0 if s == 2.5 else 200.0
    d = DEPTH[r]
    nets = ["stu", "map", "vad", d, "clips", "vipl"] + (["sup"] if s else []) + (["mpc"] if m in "GX" else [])
    per = {"stu": 20.0, "map": 100.0, "vad": 25.0, d: 1000.0 / f, "clips": 1000.0 / f, "vipl": 1000.0 / f, "sup": 1000.0 / s if s else 0,
           "mpc": 20.0}
    prof = {n: PROF[n][0] for n in nets}
    prof["_src"] = {n: PROF[n][1] for n in nets}
    json.dump(prof, open(f"{out}/prof_{cfg}.json", "w"), indent=1)
    wl = {"_comment": f"case-tables {cfg} (PRELIMINARY): mode {m}, navigation {r} {f} Hz, support {s:g} Hz; every network periodic "
                      f"with hard windows; hyperperiod {H:g} ms (mk_solve_case.py)",
          "hyperperiod_ms": H,
          "scheduler": {"random_seed": 42, "solver_verbosity": 1, "time_limit": 900, "cpsat_time_limit": 900.0, "use_profiled": True,
                        "prune_periodic": False, "restrict_makespan_to_nonperiodic": True, "machine_combination_mode": "shard",
                        "enable_impls": False, "enforce_same_processor_combinations": True},
          "networks": {n: {"id": i, "period": per[n], "window_duration": per[n]} for i, n in enumerate(nets)},
          "edges": [{"from": d, "to": "vipl"}, {"from": "clips", "to": "vipl"}]}
    json.dump(wl, open(f"{out}/wl_{cfg}.json", "w"), indent=1)
    return H


if __name__ == "__main__":
    out = sys.argv[1]
    os.makedirs(out, exist_ok=True)
    json.dump(groups(), open(f"{out}/groups.json", "w"), indent=1)
    for c in sys.argv[2:]:
        print(c, write(out, c))
