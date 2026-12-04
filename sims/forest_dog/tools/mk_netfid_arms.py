#!/usr/bin/env python3
"""netfid arm lists: network quality at fixed rate and latency (network-fidelity sweep, 2026-12-03).

  mk_netfid_arms.py OUT.json [--arms top,d266,d168,noseg,vlite,geoplan,oracle] [--speeds 1.0,2.0]

Every arm: plan at 5 Hz, plan applied 100 ms (sim time) after capture, YOLOv8n@320 person gate on the same frame
(0.565 ms), stopping-distance safety model (halt 0.1 v + v^2/6 + 0.3 m, slow 2 x halt), the fast blind student
(dog loco "fast"), curvature pure-pursuit follower (pp, weave-diag), planner goal 5 / 5 / 6 m at 1.0 / 1.5 / 2.0 m/s.
Arms (perception -> planner):
  top      DA-V2 252x448 + CLIPSeg@352 p5 -> ViPlanner      (the R0 rung)
  d266     DA-V2 154x266 + CLIPSeg@160 p4 -> ViPlanner      (depth resolution)
  d168     DA-V2 98x168  + CLIPSeg@96 p4  -> ViPlanner      (small depth and segmentation)
  noseg    DA-V2 154x266 + geometric semantics -> ViPlanner (G2-style, no segmentation network)
  vlite    DA-V2 154x266 + CLIPSeg@160 p4 -> ViPlanner-lite (semantic encoder on 180x320)
  geoplan  DA-V2 98x168 -> GeoPlan (geometric planner, no semantics)
  oracle   ground-truth z-depth + ground-truth semantics -> ViPlanner
Staged (amendment 4): fd128 FastDepth-128 96x160 (sim fine-tuned) + CLIPSeg@160 -> ViPlanner; lrs DA-V2 154x266 +
LR-ASPP-S@180x320 -> ViPlanner; k1f FastDepth-128 96x160 + LR-ASPP-S@180x320 -> ViPlanner-lite.
Amendment 5: lm Lite-Mono 96x160 (sim fine-tuned) + CLIPSeg@160 -> ViPlanner.
"""
import argparse, json

ARMS = {
    "top": dict(sem="clipseg_lr", depth="dav2_fp32", dhw=[252, 448], seg_size=352, prompts="p5"),
    "d266": dict(sem="clipseg_lr", depth="dav2_fp32", dhw=[154, 266], seg_size=160, prompts="p4"),
    "d168": dict(sem="clipseg_lr", depth="dav2_fp32", dhw=[98, 168], seg_size=96, prompts="p4"),
    "noseg": dict(sem="geo", depth="dav2_fp32", dhw=[154, 266]),
    "vlite": dict(sem="clipseg_lr", depth="dav2_fp32", dhw=[154, 266], seg_size=160, prompts="p4", planner="vip_lite", shw=[180, 320]),
    "geoplan": dict(sem="none", depth="dav2_fp32", dhw=[98, 168], planner="geoplan"),
    "oracle": dict(sem="gt", depth="gt"),
    # staged networks (PREDECLARE amendment 4; vip_netfid.py, snapshots in $NETFID_NETS)
    "fd128": dict(sem="clipseg_lr", depth="nn_fastdepth128", dhw=[96, 160], dckpt="fd128.pt", seg_size=160, prompts="p4"),
    "lrs": dict(sem="lraspp", seg_arch="small", seg_ckpt="seg_small.pt", seg_hw=[180, 320], depth="dav2_fp32", dhw=[154, 266]),
    "k1f": dict(sem="lraspp", seg_arch="small", seg_ckpt="seg_small.pt", seg_hw=[180, 320], depth="nn_fastdepth128", dhw=[96, 160],
                dckpt="fd128.pt", planner="vip_lite", shw=[180, 320]),
    # amendment 5: Lite-Mono 96x160 (k1-newnets sim fine-tune, final iteration), litemono_src + timm stand-in in $NETFID_NETS
    "lm": dict(sem="clipseg_lr", depth="nn_litemono", dhw=[96, 160], dckpt="lm.pt", seg_size=160, prompts="p4"),
}
# amendment 6 (board numerics): the same arm with ViPlanner (full or lite) through the exact q8 emulator (vipl_q8emu.py)
for _b in ("d266", "vlite", "k1f"):
    ARMS[_b + "q8"] = dict(ARMS[_b], backend="q8")
SAFETY = dict(det="yolov8n@320", conf=0.25, corridor_m=0.45, hold_s=0.5)
GOAL = {1.0: 5.0, 1.5: 5.0, 2.0: 6.0, 2.5: 7.0}


def interp(tab, v):
    ks = sorted(tab)
    if v <= ks[0]: return tab[ks[0]]
    if v >= ks[-1]: return tab[ks[-1]]
    for a, b in zip(ks, ks[1:]):
        if a <= v <= b: return tab[a] + (tab[b] - tab[a]) * (v - a) / (b - a)


ap = argparse.ArgumentParser()
ap.add_argument("out"); ap.add_argument("--arms", default="top,d266,d168,noseg,vlite,geoplan,oracle"); ap.add_argument("--speeds", default="1.0,2.0")
ap.add_argument("--hz", type=float, default=5.0); ap.add_argument("--lat_ms", type=float, default=100.0)
a = ap.parse_args()
out = []
for v in [float(x) for x in a.speeds.split(",")]:
    h = 0.1 * v + v * v / 6.0 + 0.3
    for n in a.arms.split(","):
        vip = dict(ARMS[n], dscale="ground", hz=a.hz, npu_ms=a.lat_ms, yolo_ms=0.565)
        out.append(dict(name=f"{n}_v{v}", plan="vip", persons="none", dog=dict(loco="fast"), pp=1,
                        safety=dict(SAFETY, halt_m=round(h, 3), slow_m=round(2 * h, 3)), speed=v, vip=vip,
                        vip_goal=round(interp(GOAL, v), 3)))
json.dump(out, open(a.out, "w"), indent=1)
print(len(out), "arms ->", a.out)
