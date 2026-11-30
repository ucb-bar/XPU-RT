#!/usr/bin/env python3
"""A7 vendor arm on the K1 'full' cells (A16 static XPU-RT builds): ROS 2 cfg per cell from the K1 spec
(k1/xpurt/data/toplevel/vsros_k1/networks_k1a8_<fam>_full.json) and the K1 A17 selection; builds and inputs from
/root/dima_vsros_a7_k1/onnx (= onnx_a15).  mkcfg_k1.py <selection.json> -> k1a16/cfg/<fam>.cfg"""
import json, sys
sel = json.load(open(sys.argv[1])); RO = "/root/dima_vsros_a7_k1/onnx"
# K1 XPU-RT primary cell per family (K1 agent, 2026-11-30)
CELL = {"3net": "k1a24_3net_full", "control_mix": "k1a24_control_mix_full", "saturation": "k1a25_saturation_full",
        "perception_heavy": "k1a25_perception_heavy_full", "bimodal": "k1a25_bimodal_full", "depth_contended": "k1a25_depth_contended_full",
        "tight_loop_hot": "k1a8_tight_loop_hot_full", "scale_ladder": "k1a8_scale_ladder_full"}
for c in (sys.argv[2:] or CELL):
    S = json.load(open(f"/scratch2/dima/vsros_sweep/k1/xpurt/data/toplevel/vsros_k1/networks_{CELL[c]}.json"))["networks"]; L = []
    for n, v in S.items():
        s = sel[n]; per = v.get("period")
        p, k, w = (per * 1000, v["num_instances"], v["window_duration"] * 1000) if per else (0, v.get("num_instances", 1), 0)
        L.append(f"net {n} {s['runtime']} {p:.3f} {k} {w:.3f} {RO}/{n}.{s['precision']}.onnx {RO}/{n}.calib.bin {RO}/{n}.ref_calib.bin")
    open(f"/scratch2/dima/vsros_sweep/a7_riscv/k1a16/cfg/{c}.cfg", "w").write("\n".join(L) + "\n")
