#!/usr/bin/env python3
"""A7 plan per K3 family cell: arm xpcp (primary XPU-RT arm, unchanged from plan_a5.json) + arm ros (ROS 2 + best
existing runtime, harness ros2_ort, the per-network selection). Release parameters from the cell's A5 ROS 2 config.

  mkplan_k3.py <selection.json> <cell> [...]   -> a7_riscv/k3/<cell>/{ros_cfg_a7.txt,plan_a7.json}
"""
import json, os, sys
K3 = "/scratch2/dima/vsros_sweep/k3"; A7 = "/scratch2/dima/vsros_sweep/a7_riscv"; RO = "/root/dima_vsros_a7/onnx"
sel = json.load(open(sys.argv[1]))
for cell in sys.argv[2:]:
    out = f"{A7}/k3/{cell}"; os.makedirs(out, exist_ok=True)
    lines, dropped = [], []
    for l in open(f"{K3}/bins/{cell}/ros_cfg_default.txt"):
        x = l.split()
        if not x or x[0] != "net": continue
        name, per, n, win = x[1], x[4], x[5], x[6]
        if name not in sel: dropped.append(name); continue
        s = sel[name]
        lines.append(f"net {name} {s['runtime']} {per} {n} {win} {RO}/{name}.{s['precision']}.onnx {RO}/{name}.calib.bin {RO}/{name}.ref_calib.bin")
    open(f"{out}/ros_cfg_a7.txt", "w").write("\n".join(lines) + "\n")
    p = json.load(open(f"{K3}/bins/{cell}/plan_a5.json"))
    xp = [a for a in p["arms"] if a["name"] == "xpcp"][0]
    ros = [a for a in p["arms"] if a["name"] == "ros"][0]
    rd = dict(name="ros", cfg=f"{out}/ros_cfg_a7.txt", env=[], est_s=ros.get("est_s", 14) + 4, limit_s=max(ros.get("limit_s", 60), 90),
              cmd="/root/dima_vsros_a7/board/run_ros_a7.sh")
    json.dump({"point": f"{cell}_a7", "arms": [xp, rd]}, open(f"{out}/plan_a7.json", "w"), indent=1)
    print(cell, "dropped:" if dropped else "", " ".join(dropped))
