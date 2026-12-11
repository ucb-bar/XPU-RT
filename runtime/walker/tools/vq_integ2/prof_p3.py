#!/usr/bin/env python3
"""vq-integ2: per-run response stats from walker csv traces (released tables: end - release; b2b: end - start)"""
import csv, glob, sys, numpy as np, re
D = sys.argv[1]
H = {"v4m1": 100.0, "v4m2": 20.0, "v4m3": 20.0, "n512": 20.0, "n1k": 40.0}
out = {}
for f in sorted(glob.glob(f"{D}/*.0.csv")):
    tag = f.rsplit("/", 1)[1][:-6]
    if not re.match(r"(b|bi|p|pn|pi)_", tag): continue
    R = list(csv.DictReader(open(f)))
    rel = tag.split("_")[0] in ("p", "pn", "pi")
    m = tag.split("_")[1]
    x = []
    for r in R:
        st, en, t0, ep = int(r["start_ns"]), int(r["end_ns"]), int(r["t0_ns"]), int(r["epoch"])
        x.append((en - (t0 + ep * H[m] * 1e6)) / 1e6 if rel else (en - st) / 1e6)
    x = np.array(x[1:])  # drop the first job (open / first-plan warm-up)
    out[tag] = dict(n=len(x), p50=round(float(np.median(x)), 3), p90=round(float(np.percentile(x, 90)), 3), p99=round(float(np.percentile(x, 99)), 3), max=round(float(x.max()), 3), n_over_2x=int((x > 2 * np.median(x)).sum()))
    print(f"{tag:14s} n={len(x):4d} p50 {out[tag]['p50']:7.3f} p90 {out[tag]['p90']:7.3f} p99 {out[tag]['p99']:7.3f} max {out[tag]['max']:8.3f} >2x {out[tag]['n_over_2x']}")
import json; json.dump(out, open(sys.argv[2], "w"), indent=1) if len(sys.argv) > 2 else None
