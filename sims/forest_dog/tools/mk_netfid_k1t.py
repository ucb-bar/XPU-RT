#!/usr/bin/env python3
"""netfid K1-timing arms (PREDECLARE amendment 8): the K1 fidelity rungs' networks, each run twice in the same Isaac job:
  <rung>_nf  the sweep's fixed timing: plan at 5 Hz, applied 100 ms after capture, YOLO 0.565 ms, fast student 50 Hz, no
             action delay (= every netfid arm);
  <rung>_k1  the rung's K1 timing from a k1-optab t9 trail-mode (E) table: navigation back-to-back (period = latency A =
             nav_lat_ms, b2b), YOLO observation yolo_lat_ms after capture, fast student at stu_hz (denoiser every
             50 / stu_hz control ticks, chunk rule) with the action delayed round(stu_ms / 20 ms) ticks.

  mk_netfid_k1t.py OUT.json SCHED_DIR [--rungs a,d,g,h] [--speeds 1.0,2.0]

Rung networks (k1-lightrung / case-k1 PREDECLARE_K1 rung definitions; netfid wrappers, fp32 PyTorch except ViPlanner q8
where the rung declares it, through the exact q8 emulator of amendment 6):
  k1a  DA-V2 98x168 -> GeoPlan                                       (= netfid arm geoplan)
  k1d  DA-V2 98x168 + LR-ASPP-S@180x320 -> ViPlanner-lite fp32
  k1e  DA-V2 126x224 + LR-ASPP-S@180x320 -> ViPlanner-lite fp32       (when its t9 E table lands)
  k1f  FastDepth-128 96x160 (fd128.pt) + LR-ASPP-S -> ViPlanner-lite fp32 (= netfid arm k1f; when its t9 E table lands)
  k1g  DA-V2 98x168 + LR-ASPP-S@180x320 -> ViPlanner q8
  k1h  FastDepth-128 96x160 stage-2 (fd128_g2.pt) + LR-ASPP-S -> ViPlanner q8
"""
import argparse, json, os

LRS = dict(sem="lraspp", seg_arch="small", seg_ckpt="seg_small.pt", seg_hw=[180, 320])
LITE = dict(planner="vip_lite", shw=[180, 320])
NETS = {
    "a": dict(sem="none", depth="dav2_fp32", dhw=[98, 168], planner="geoplan"),
    "d": dict(LRS, depth="dav2_fp32", dhw=[98, 168], **LITE),
    "e": dict(LRS, depth="dav2_fp32", dhw=[126, 224], **LITE),
    "f": dict(LRS, depth="nn_fastdepth128", dhw=[96, 160], dckpt="fd128.pt", **LITE),
    "g": dict(LRS, depth="dav2_fp32", dhw=[98, 168], backend="q8"),
    "h": dict(LRS, depth="nn_fastdepth128", dhw=[96, 160], dckpt="fd128_g2.pt", backend="q8"),
}
SAFETY = dict(det="yolov8n@320", conf=0.25, corridor_m=0.45, hold_s=0.5)
GOAL = {1.0: 5.0, 1.5: 5.0, 2.0: 6.0}

ap = argparse.ArgumentParser()
ap.add_argument("out"); ap.add_argument("sched_dir"); ap.add_argument("--rungs", default="a,d,g,h"); ap.add_argument("--speeds", default="1.0,2.0")
ap.add_argument("--mode", default="E"); ap.add_argument("--prefix", default="t9e_klr"); ap.add_argument("--timings", default="nf,k1")
a = ap.parse_args()
out = []
for v in [float(x) for x in a.speeds.split(",")]:
    h = 0.1 * v + v * v / 6.0 + 0.3
    for r in a.rungs.split(","):
        M = json.load(open(os.path.join(a.sched_dir, f"{a.prefix}{r}_v1.0.json")))["modes"][a.mode]
        assert M["rung"] == f"K1{r}" and (M.get("nav_trigger") == "b2b" and M.get("sup_hz", 0) == 0 or M.get("nav_trigger") == "chains"), (r, M.get("rung"))
        for tm in a.timings.split(","):
            if tm in ("rw", "rwv", "rwx", "rwxv"):      # amendment 9 / 11: rose-lite schedule walk of the t9c mode's "walk" (planned) or
                mode_ = "V" if tm.endswith("v") else "E"   # "walk_exec" (board-executed) jobs; E for rw / rwx, V for rwv / rwxv
                key_ = "walk_exec" if tm.startswith("rwx") else "walk"
                Mw = json.load(open(os.path.join(a.sched_dir, f"{a.prefix}{r}_v1.0.json")))["modes"][mode_]
                assert key_ in Mw, f"{a.prefix}{r} {mode_}: no {key_} key"
                tim = dict(hz=float(Mw["nav_hz"]), walk=dict(sched=f"$NETFID_SCHED/{a.prefix}{r}_v1.0.json", mode=mode_, t0=0.3, key=key_))
                dog = dict(loco="fast", stu_hz=float(Mw["stu_hz"]), delay=int(round(float(Mw["stu_ms"]) / 20.0)))
            elif tm == "nf":
                tim = dict(hz=5.0, npu_ms=100.0, yolo_ms=0.565); dog = dict(loco="fast")
            elif M.get("nav_trigger") == "chains":      # amendment 8c: t9c V N-chain epoch (support job not modelled: no consumer here)
                ch = [[float(c["rel_ms"]), round(float(c["plan_ms"]) - float(c["rel_ms"]), 2)] + ([round(float(c["yolo_ms"]), 2)] if c.get("yolo_ms") is not None else [])
                      for c in M["nav_chains"]]
                H = float(M.get("A_eff_ms") or M["nav_H_ms"])
                tim = dict(hz=round(1e3 * len(ch) / H, 4), npu_ms=float(M["nav_lat_ms"]), yolo_ms=float(M.get("yolo_lat_ms") or M["nav_lat_ms"]), chains=ch, H_ms=H,
                           chain_yolo_ms="plan")
                dog = dict(loco="fast", stu_hz=float(M["stu_hz"]), delay=int(round(float(M["stu_ms"]) / 20.0)))
            else:
                A = float(M["nav_lat_ms"])
                tim = dict(hz=round(1e3 / A, 4), npu_ms=A, yolo_ms=float(M["yolo_lat_ms"]))
                dog = dict(loco="fast", stu_hz=float(M["stu_hz"]), delay=int(round(float(M["stu_ms"]) / 20.0)))
            out.append(dict(name=f"k1{r}_{tm}{a.mode.lower() if a.mode != 'E' and tm in ('k1',) else ''}_v{v}", plan="vip", persons="none", dog=dog, pp=1,
                            safety=dict(SAFETY, halt_m=round(h, 3), slow_m=round(2 * h, 3)), speed=v,
                            vip=dict(NETS[r], dscale="ground", **tim), vip_goal=GOAL[v],
                            k1t=dict(table=f"{a.prefix}{r}_v1.0.json", mode=("V" if tm in ("rwv", "rwxv") else "E" if tm in ("rw", "rwx") else a.mode), timing=tm)))
json.dump(out, open(a.out, "w"), indent=1)
print(len(out), "arms ->", a.out)
