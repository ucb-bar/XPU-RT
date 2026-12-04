#!/usr/bin/env python3
"""forest-dyn-aware arm lists: stack ablation x perception rung x person-detector size / rate / latency x speed.

  mk_aware_arms.py OUT.json --speeds 0.5,0.8,1.0 [--set full|fast|smoke]

Arm name: <stack>_<rung>_<det>_d<det Hz>_L<added det latency ms>_v<speed>
  stack B  baseline: corridor-and-range YOLO gate (vip_safety.py, detector at the plan rate), ViPlanner path follower
        T  + tracker / TTC gate (vip_aware.py gate "ttc"), ViPlanner path follower
        F  corridor gate + obstacle-aware follower (vip_aware.py follow "obs")
        A  both
Plan: ViPlanner at 10 Hz for every arm, plan latency = the rung's NPU ms (R2 35.0 board, R3 27.2 vq_light_percep).
Person detector NPU ms (det_ms, applied as the detection's release delay; utilisation = det_ms x det Hz):
  n320 YOLOv8n@320 0.565 ms (measured, as forest-dynamic); n640 YOLOv8n@640, s640 YOLOv8s@640, m640 YOLOv8m@640:
  ESTIMATES scaled by GFLOPs from n320 (2.2 / 8.7 / 28.6 / 79.0 GFLOPs): 2.23 / 7.35 / 20.3 ms.
"""
import argparse, json

RUNGS = {
    "R2": dict(sem="clipseg_lr", depth="dav2_fp32", dhw=[252, 448], seg_size=160, prompts="p4", npu_ms=35.0),
    "R3": dict(sem="clipseg_lr", depth="dav2_fp32", dhw=[210, 378], seg_size=160, prompts="p4", npu_ms=27.2),
}
DETS = {"n320": ("yolov8n@320", 0.565), "n640": ("yolov8n@640", 2.23), "s640": ("yolov8s@640", 7.35),
        "m640": ("yolov8m@640", 20.3)}
SAFETY = dict(det="yolov8n@320", conf=0.25, halt_m=1.5, slow_m=3.0, corridor_m=0.45, hold_s=0.5)


def arm(stack, rung, det, hz, lat, v):
    d, ms = DETS[det]
    vip = dict(RUNGS[rung], dscale="ground", yolo_ms=0.565, hz=10)
    a = dict(name=f"{stack}_{rung}_{det}_d{hz}_L{lat}_v{v}", plan="vip", persons="none", dog=dict(loco="student"), speed=v, vip=vip)
    gate = "ttc" if stack in ("T", "A") else "corridor"
    follow = "obs" if stack in ("F", "A") else "vip"
    if gate == "corridor":
        a["safety"] = dict(SAFETY)
    if stack != "B":
        a["aware"] = dict(gate=gate, follow=follow, det=d, det_hz=hz, det_ms=ms, det_lat_ms=lat)
    return a


ap = argparse.ArgumentParser()
ap.add_argument("out"); ap.add_argument("--speeds", default="0.5,0.8,1.0"); ap.add_argument("--set", default="full")
a = ap.parse_args()
arms = []
for v in [float(x) for x in a.speeds.split(",")]:
    if a.set == "smoke":
        L = [("B", "R2", "n320", 10, 0), ("T", "R2", "n320", 10, 0), ("F", "R2", "n320", 10, 0), ("A", "R2", "n320", 10, 0),
             ("A", "R2", "s640", 20, 0)]
    elif a.set == "fast":
        L = [("B", "R2", "n320", 10, 0), ("T", "R2", "n320", 10, 0), ("F", "R2", "n320", 10, 0), ("A", "R2", "n320", 10, 0),
             ("A", "R2", "n320", 20, 0), ("A", "R2", "n640", 20, 0), ("A", "R2", "s640", 10, 0), ("A", "R3", "n320", 10, 0)]
    else:
        L = [("B", "R2", "n320", 10, 0), ("T", "R2", "n320", 10, 0), ("F", "R2", "n320", 10, 0)]
        L += [("A", r, d, hz, 0) for r in ("R2", "R3") for d in ("n320", "n640", "s640") for hz in (5, 10, 20)]
        L += [("A", "R2", "n320", 10, lat) for lat in (50, 100, 200)]
        L += [("A", "R2", "m640", 10, 0)]
    arms += [arm(*x, v) for x in L]
json.dump(arms, open(a.out, "w"), indent=1)
print(len(arms), "arms ->", a.out)
