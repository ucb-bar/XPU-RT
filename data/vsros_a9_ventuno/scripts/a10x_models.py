#!/usr/bin/env python3
"""A10 arm models file (a10x/models.txt) from the final vendor selection (A17 over A15): QNN HTP contexts per network
(recalibrated w8a8 or the A7 fp16), the trained FastDepth fp16 context, ORT fp32 MLPs (A7 / A13a)."""
import csv, os
A = "/scratch2/dima/vsros_sweep/a9_ventuno"; B = "/home/arduino/vq/vsros"
sel = {r["network"]: r["new_selected"] for r in csv.DictReader(open(f"{A}/results/a15_vendor_selection.csv"))}
if os.path.exists(f"{A}/results/a17_vendor_selection.csv"):
    for r in csv.DictReader(open(f"{A}/results/a17_vendor_selection.csv")):
        b = r["a17_selected"]
        if "w8a8" in b: sel[r["network"]] = "htp_w8a8"
        elif "fp16" in b: sel[r["network"]] = "htp_fp16"
src = open("/scratch2/dima/vsros_sweep/ventuno/a10/run/models.txt").read().split("\n")
out = ["# vsros A12/A12b/A15/A17 A10 arm: final vendor selections, trained FastDepth 224 fp16, ORT fp32 MLPs"]
for l in src:
    if not l.startswith("model "): continue
    w = l.split(); n = w[1].split("@")[0]
    if w[2] == "qrun":
        if n == "fastdepth":
            ctx, inp = f"{B}/a9/fd/ctx/fastdepth_fp16.bin", f"{B}/a9/a10x/in_fastdepth.txt"
        else:
            ctx = f"{B}/a9/a15/{n}/ctx/{n}_w8a8.bin" if sel.get(n) == "htp_w8a8" else f"{B}/a7/m/{n}/ctx/{n}_fp16.bin"
            inp = w[6]
        l = " ".join(w[:5] + [ctx, inp])
    out.append(l)
open(f"{A}/a10x/models.txt", "w").write("\n".join(out) + "\n")
for l in out[1:]:
    w = l.split()
    if w[2] == "qrun": print(w[1], w[5].split("/")[-1])
