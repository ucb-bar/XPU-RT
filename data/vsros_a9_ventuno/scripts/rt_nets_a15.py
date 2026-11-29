#!/usr/bin/env python3
"""A7 vendor arm net spec for one cell after A15 (recalibrated w8a8 / fp16 selections, a9/results/a15_vendor_selection.csv),
A14 trained FastDepth (fp16 context, A14 held input), A13a fp32 MLPs (ORT CPU fp32, as A7 selected). Format of
ventuno/a7/rt_nets.py: name:-1:period_us:instances:backend:file:input:ref:onnx-output-order."""
import csv, json, sys
sys.path.append("/scratch2/dima/vsros_sweep/ventuno/a7/pylib"); import onnx
VS = "/scratch2/dima/vsros_sweep/ventuno"; A = "/scratch2/dima/vsros_sweep/a9_ventuno"; B = "/home/arduino/vq/vsros"
sel = json.load(open(f"{VS}/a7/selection.json"))
new = {r["network"]: r["new_selected"] for r in csv.DictReader(open(f"{A}/results/a15_vendor_selection.csv"))}
# A17 (absolute bars) supersedes the A15 relative rule when its table exists
import os
if os.path.exists(f"{A}/results/a17_vendor_selection.csv"):
    for r in csv.DictReader(open(f"{A}/results/a17_vendor_selection.csv")):
        b = r["a17_selected"]
        new[r["network"]] = "htp_w8a8" if "w8a8" in b else "htp_fp16" if "fp16" in b else "ort_cpu_fp32" if "ORT" in b else new.get(r["network"])
spec = json.load(open(f"{A}/specs/{sys.argv[1]}.json"))["networks"]
toks = []
for n, v in spec.items():
    per = int(round(v["period"] * 1000)) if v.get("period") else 0
    inst = v.get("num_instances", 1) if v.get("period") else 1
    if n == "fastdepth":   # A17: QNN w8a8 fails the d1 bar (0.7608 < 0.7636); fp16 passes
        toks.append(f"{n}:-1:{per}:{inst}:qnn_htp:{B}/a9/fd/ctx/fastdepth_fp16.bin:{B}/a9/a10x/fd/in.raw:{B}/a9/a10x/fd/ref.raw:output")
        continue
    c = new.get(n, sel[n]["selected"])
    f = {"htp_w8a8": f"{B}/a9/a15/{n}/ctx/{n}_w8a8.bin", "htp_fp16": f"{B}/a7/m/{n}/ctx/{n}_fp16.bin",
         "ort_cpu_fp32": f"{B}/a7/m/{n}/{n}.onnx"}[c]
    be = "ort_cpu" if c == "ort_cpu_fp32" else "qnn_htp"
    order = "+".join(o.name for o in onnx.load(f"{VS}/a7/m/{n}/{n}.onnx", load_external_data=False).graph.output)
    toks.append(f"{n}:-1:{per}:{inst}:{be}:{f}:{B}/a7/m/{n}/held/h0/in.raw:{B}/a7/m/{n}/held/h0/ref.raw:{order}")
print(",".join(toks))
