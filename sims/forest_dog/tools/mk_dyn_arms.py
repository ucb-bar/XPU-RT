#!/usr/bin/env python3
"""forest-dynamic arm lists: perception rung x plan rate x commanded speed, board-modelled plan latency.

  mk_dyn_arms.py OUT.json [--rungs R0,R2,R5,G2] [--hz 5,10,20] [--speeds 0.5,0.8,1.0] [--umax 1.0]

Rungs (vq_light_percep REPORT.md; R0 / R2 plan latency as measured on the board, R5 / G2 the ladder's NPU ms per frame):
  R0  DA-V2 252x448 + CLIPSeg@352 p5   60.0 ms
  R2  DA-V2 252x448 + CLIPSeg@160 p4   35.0 ms
  R5  DA-V2 154x266 + CLIPSeg@160 p4   21.3 ms
  G2  DA-V2 154x266, geometric semantics (seg-free)   12.8 ms
A (rung, rate) pair is kept when its NPU utilisation latency x rate <= umax (R0 at 20 Hz would need 120 %).
YOLOv8n runs first on the NPU (0.565 ms) at the plan rate; the safety layer is the forest_dog default.
"""
import argparse, json

RUNGS = {
    "R0": dict(sem="clipseg_lr", depth="dav2_fp32", dhw=[252, 448], seg_size=352, prompts="p5", npu_ms=60.0),
    "R2": dict(sem="clipseg_lr", depth="dav2_fp32", dhw=[252, 448], seg_size=160, prompts="p4", npu_ms=35.0),
    "R5": dict(sem="clipseg_lr", depth="dav2_fp32", dhw=[154, 266], seg_size=160, prompts="p4", npu_ms=21.3),
    "G2": dict(sem="geo", depth="dav2_fp32", dhw=[154, 266], npu_ms=12.8),
}
SAFETY = dict(det="yolov8n@320", conf=0.25, halt_m=1.5, slow_m=3.0, corridor_m=0.45, hold_s=0.5)

ap = argparse.ArgumentParser()
ap.add_argument("out"); ap.add_argument("--rungs", default="R0,R2,R5,G2"); ap.add_argument("--hz", default="5,10,20")
ap.add_argument("--speeds", default="0.5,0.8,1.0"); ap.add_argument("--umax", type=float, default=1.0)
a = ap.parse_args()
arms = []
for v in [float(x) for x in a.speeds.split(",")]:
    for r in a.rungs.split(","):
        for hz in [int(x) for x in a.hz.split(",")]:
            R = RUNGS[r]
            if R["npu_ms"] * hz / 1000.0 > a.umax + 1e-9:
                continue
            vip = dict(R, dscale="ground", yolo_ms=0.565, hz=hz)
            arms.append(dict(name=f"{r}_h{hz}_v{v}", plan="vip", persons="none", dog=dict(loco="student"),
                             safety=dict(SAFETY), speed=v, vip=vip))
json.dump(arms, open(a.out, "w"), indent=1)
print(len(arms), "arms ->", a.out)
