#!/usr/bin/env python3
"""planner-eval arm lists (harness/lp_plan.py). Every arm: the forest-dyn-aware baseline stack B_R2 (CLIPSeg-LR 160 p4 +
DA-V2 fp32 252x448 metric depth, YOLOv8n@320 corridor gate, Go1 diffusion student), planning at 10 Hz.

  mk_pe_arms.py OUT.json --speed 1.0 --arms A0,A1,A2,A3,B1,B2,B3,C1,C2 [--record]

  A0  ViPlanner, CMU follower (today's stack)        A1  ViPlanner, pure-pursuit follower
  A2  A1 + world-frame blend (tau 1.0 s) + B-spline  A3  A2 + MPPI refinement on the projected CLIPSeg grid
  B1  X-NavDP Go2, gradient-free prefix inpainting   B2  X-NavDP Go2, no consistency guidance
  B3  B1 + CLIPSeg trail-cost re-ranking             C1  OmniVLA-edge, 2-D pose goal       C2  MBRA point goal (ONNX)
Plan delay (modelled NPU ms, as forest-dyn-aware): 35 ms (perception chain + ViPlanner) for A arms; B arms 100 ms
(DA-V2 + an X-NavDP inpainting pass, ~96 GMAC fp16 on the HTP: survey estimate, not measured); C arms 35 ms
(RGB-only planners below ViPlanner's MACs; the chain's DA-V2 / CLIPSeg still run for the safety layer's ranging).
"""
import argparse, json
VIP = dict(sem="clipseg_lr", depth="dav2_fp32", dhw=[252, 448], seg_size=160, prompts="p4", npu_ms=35.0, dscale="ground", yolo_ms=0.565, hz=10)
SAFETY = dict(det="yolov8n@320", conf=0.25, halt_m=1.5, slow_m=3.0, corridor_m=0.45, hold_s=0.5)
FOLLOW = "pp"
LP = {
    "A0": None,
    "A1": dict(planner="vip", follow=FOLLOW),
    "A2": dict(planner="vip", smooth=1.0, spline=1, follow=FOLLOW),
    "A3": dict(planner="vip", smooth=1.0, spline=1, mppi=1, follow=FOLLOW),
    "B1": dict(planner="xnavdp", guide="inpaint", follow=FOLLOW),
    "B2": dict(planner="xnavdp", guide="none", follow=FOLLOW),
    "B3": dict(planner="xnavdp", guide="inpaint", rerank=1, follow=FOLLOW),
    "C1": dict(planner="omni", follow=FOLLOW),
    "C2": dict(planner="mbra", follow=FOLLOW),
}
NPU = {"B": 100.0}
ap = argparse.ArgumentParser(); ap.add_argument("out"); ap.add_argument("--speed", type=float, default=1.0)
ap.add_argument("--arms", default=",".join(LP)); ap.add_argument("--follow", default=None, help="override follower for every lp arm")
a = ap.parse_args()
out = []
for k in a.arms.split(","):
    v = dict(VIP, npu_ms=NPU.get(k[0], 35.0))
    arm = dict(name=f"{k}_v{a.speed:.1f}", plan="vip", persons="none", dog=dict(loco="student"), speed=a.speed, vip=v, safety=dict(SAFETY))
    if LP[k] is not None:
        arm["lp"] = dict(LP[k], **({"follow": a.follow} if a.follow else {}))
    out.append(arm)
json.dump(out, open(a.out, "w"), indent=1)
print(a.out, [x["name"] for x in out])
