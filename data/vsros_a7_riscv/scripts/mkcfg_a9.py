#!/usr/bin/env python3
"""A7 vendor arm paired with the A9 K3 XPU-RT primary: ROS 2 cfg per cell from the A9 spec (a9_k3/work/specs/<cell>.json:
period, num_instances, window; aperiodic = no period, 1 instance) and the A15 selection (codegen threshold base), builds
and inputs from /root/dima_vsros_a7/onnx_a15 (bank calibration sample 0 = the A9 builds' golden sample).
  mkcfg_a9.py <selection.json> -> k3a9/<cell>.cfg"""
import json, sys
sel = json.load(open(sys.argv[1])); RO = "/root/dima_vsros_a7/onnx_a15"
for c in ("3net", "bimodal", "control_mix", "depth_contended", "perception_heavy", "saturation", "scale_ladder", "tight_loop_hot"):
    S = json.load(open(f"/scratch2/dima/vsros_sweep/a9_k3/work/specs/{c}.json"))["networks"]; L = []
    for n, v in S.items():
        s = sel[n]; per = v.get("period")
        p, k, w = (per * 1000, v["num_instances"], v["window_duration"] * 1000) if per else (0, 1, 0)
        L.append(f"net {n} {s['runtime']} {p:.3f} {k} {w:.3f} {RO}/{n}.{s['precision']}.onnx {RO}/{n}.calib.bin {RO}/{n}.ref_calib.bin")
    open(f"/scratch2/dima/vsros_sweep/a7_riscv/k3a9/{c}.cfg", "w").write("\n".join(L) + "\n")
    print(c, len(L))
