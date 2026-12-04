#!/usr/bin/env python3
"""forest-speed arm lists: perception rung x plan rate x commanded speed (1.0-2.5 m/s), board-modelled plan latency,
speed-scaled planner goal, follower look-ahead and safety-layer distances.

  mk_speed_arms.py OUT.json [--rungs R0,R2,R3,R5] [--hz 5,10,20] [--speeds 1.0,1.5,2.0,2.5] [--umax 1.2]
                   [--loco fast] [--scale 1] [--tag ""]

Rungs (vq_light_percep REPORT.md ladder; R0 / R2 plan latency as measured on the board and used by forest-dynamic,
R3 / R5 the ladder's NPU ms per frame):
  R0  DA-V2 252x448 + CLIPSeg@352 p5   60.0 ms
  R2  DA-V2 252x448 + CLIPSeg@160 p4   35.0 ms
  R3  DA-V2 210x378 + CLIPSeg@160 p4   27.2 ms
  R5  DA-V2 154x266 + CLIPSeg@160 p4   21.3 ms
A (rung, rate) pair is kept when its NPU utilisation latency x rate <= umax. The default umax 1.2 keeps R0 at 20 Hz
(1.20 of the NPU), which the board cannot run: it is the "configuration you would want" reference arm, marked
"infeasible" in the arm (key board_feasible false when latency x rate > 0.91, the scheduler's cap).

Speed scaling (--scale 1; forest-speed [D] decisions, the 1.0 m/s values equal the forest-dynamic defaults):
  planner goal     vip_goal = 5, 5, 6, 7 m at 1.0, 1.5, 2.0, 2.5 m/s (loco-fast's values: ~2.8 s of travel at 2.5 m/s)
  follower look    look = 1.0, 1.0, 1.2, 1.5 m (loco-fast's values: >= 0.6 s of travel)
  safety layer     halt_m = 1.5 v, slow_m = 3.0 v for v >= 1 (constant time to contact: 1.5 s halt, 3.0 s slow-down)
--scale 0 keeps the 1.0 m/s values at every speed (ablation).
--safety ttc (default, as above) | sd: stopping-distance model (speed-percep [D], main session 2026-12-03):
  halt_m = 0.1 v + v^2 / 6 + 0.3 m (stop fitted to the measured forest halts + margin), slow_m = 2 halt_m;
  0.57 / 0.83 / 1.17 / 1.59 m halt at 1.0 / 1.5 / 2.0 / 2.5 m/s.
Locomotion: --loco fast = go1_forest kind "fast" (no per-skill clamp; the 1.0 m/s curve cap of the Stage 3 skill rule
and the 1.5 m/s trot cap do not apply); the checkpoint is the harness's --fast_student.
"""
import argparse, json

RUNGS = {
    "R0": dict(sem="clipseg_lr", depth="dav2_fp32", dhw=[252, 448], seg_size=352, prompts="p5", npu_ms=60.0),
    "R2": dict(sem="clipseg_lr", depth="dav2_fp32", dhw=[252, 448], seg_size=160, prompts="p4", npu_ms=35.0),
    "R3": dict(sem="clipseg_lr", depth="dav2_fp32", dhw=[210, 378], seg_size=160, prompts="p4", npu_ms=27.2),
    "R5": dict(sem="clipseg_lr", depth="dav2_fp32", dhw=[154, 266], seg_size=160, prompts="p4", npu_ms=21.3),
    "G2": dict(sem="geo", depth="dav2_fp32", dhw=[154, 266], npu_ms=12.8),
}
SAFETY = dict(det="yolov8n@320", conf=0.25, halt_m=1.5, slow_m=3.0, corridor_m=0.45, hold_s=0.5)
GOAL = {1.0: 5.0, 1.5: 5.0, 2.0: 6.0, 2.5: 7.0}
LOOK = {1.0: 1.0, 1.5: 1.0, 2.0: 1.2, 2.5: 1.5}
CAP = 0.91


def interp(tab, v):
    ks = sorted(tab)
    if v <= ks[0]: return tab[ks[0]]
    if v >= ks[-1]: return tab[ks[-1]]
    for a, b in zip(ks, ks[1:]):
        if a <= v <= b: return tab[a] + (tab[b] - tab[a]) * (v - a) / (b - a)


ap = argparse.ArgumentParser()
ap.add_argument("out"); ap.add_argument("--rungs", default="R0,R2,R3,R5"); ap.add_argument("--hz", default="5,10,20")
ap.add_argument("--speeds", default="1.0,1.5,2.0,2.5"); ap.add_argument("--umax", type=float, default=1.2)
ap.add_argument("--safety", default="ttc"); ap.add_argument("--loco", default="fast"); ap.add_argument("--scale", type=int, default=1); ap.add_argument("--tag", default="")
a = ap.parse_args()
arms = []
for v in [float(x) for x in a.speeds.split(",")]:
    vs = v if a.scale else 1.0
    for r in a.rungs.split(","):
        for hz in [int(x) for x in a.hz.split(",")]:
            R = RUNGS[r]; u = R["npu_ms"] * hz / 1000.0
            if u > a.umax + 1e-9:
                continue
            vip = dict(R, dscale="ground", yolo_ms=0.565, hz=hz)
            if a.safety == "sd":
                h_ = 0.1 * v + v * v / 6.0 + 0.3; saf = dict(SAFETY, halt_m=round(h_, 3), slow_m=round(2 * h_, 3))
            else:
                saf = dict(SAFETY, halt_m=round(1.5 * max(1.0, vs), 3), slow_m=round(3.0 * max(1.0, vs), 3))
            arms.append(dict(name=f"{r}_h{hz}_v{v}{a.tag}", plan="vip", persons="none", dog=dict(loco=a.loco),
                             safety=saf, speed=v, vip=vip, vip_goal=round(interp(GOAL, vs), 3), look=round(interp(LOOK, vs), 3),
                             npu_util=round(u, 3), board_feasible=bool(u <= CAP)))
json.dump(arms, open(a.out, "w"), indent=1)
print(len(arms), "arms ->", a.out)
