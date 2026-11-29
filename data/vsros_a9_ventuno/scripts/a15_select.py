#!/usr/bin/env python3
"""A15: vendor candidates on the A8 held-out inputs (rel-L2 vs fp32, A7 metric), A7 rule: correct if rel-L2 <=
max(2 x our ModelBlaster int8 rel-L2 (the A9 k3ir build, same held set), 0.02); fastest correct is selected.
w8a8 = recalibrated on the 32-sample bank (A15); fp16 = the A7 context (no calibration); gpu / ort candidates keep
their A7 latency (all slower than both htp candidates on every network) and are used only if both htp candidates fail."""
import csv, json, re
import numpy as np
A = "/scratch2/dima/vsros_sweep/a9_ventuno"; A7 = "/scratch2/dima/vsros_sweep/ventuno/a7"
old = json.load(open(f"{A7}/selection.json")); sel9 = list(csv.DictReader(open(f"{A}/results/selection_table.csv")))
lat = {}
for l in open(f"{A}/logs/a15_eval.out"):
    m = re.match(r"A15 (\S+) (\S+) RESULT iters .* median_ms ([\d.]+)", l)
    if m: lat[(m.group(1), m.group(2))] = float(m.group(3))
rows = []
for n in sorted({k[0] for k in lat}):
    ref = np.load(f"{A}/builds/{n}/ref.npy")
    ours = next(float(r["rel_l2_mean"]) for r in sel9 if r["network"] == n and r["config"] == "b1")
    thr = max(2 * ours, 0.02)
    cand = {}
    for c, d in (("htp_w8a8_a15", "out_w8a8"), ("htp_fp16", "out_fp16")):
        import os, sys
        sys.path.append(f"{A7}/pylib"); import onnx
        order = [o.name for o in onnx.load(f"{A7}/m/{n}/{n}.onnx", load_external_data=False).graph.output]
        def fn(i, nm):
            for c in (f"{nm}.raw", f"_{nm}.raw"):
                if os.path.exists(f"{A}/a15/{n}/{d}/Result_{i}/{c}"): return f"{A}/a15/{n}/{d}/Result_{i}/{c}"
            raise SystemExit(f"{n} {d}: no output {nm}")
        y = np.stack([np.concatenate([np.fromfile(fn(i, nm), np.float32) for nm in order]) for i in range(8)]).astype(np.float64)
        rel = float(np.mean([np.linalg.norm(y[i] - ref[i]) / np.linalg.norm(ref[i]) for i in range(8)]))
        cand[c] = dict(ms=lat[(n, c)], rel=rel, correct=rel <= thr)
    ok = [c for c in cand if cand[c]["correct"]]
    new = min(ok, key=lambda c: cand[c]["ms"]) if ok else "gpu/ort (A7 latencies)"
    o = old[n]
    rows.append(dict(network=n, old_selected=o["selected"], old_w8a8_rel=o["candidates"]["htp_w8a8"]["rel_l2"],
                     old_w8a8_ms=o["candidates"]["htp_w8a8"]["median_ms"], old_fp16_ms=o["candidates"]["htp_fp16"]["median_ms"],
                     ours_int8_rel=ours, threshold=thr, w8a8_a15_ms=cand["htp_w8a8_a15"]["ms"], w8a8_a15_rel=cand["htp_w8a8_a15"]["rel"],
                     fp16_ms=cand["htp_fp16"]["ms"], fp16_rel=cand["htp_fp16"]["rel"], new_selected=new.replace("_a15", "")))
w = csv.DictWriter(open(f"{A}/results/a15_vendor_selection.csv", "w", newline=""), fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
for r in rows:
    print(f"{r['network']:15s} old {r['old_selected']:9s} (w8a8 1-sample rel {r['old_w8a8_rel']:.3f} on A7 held) -> new {r['new_selected']:9s} "
          f"w8a8_a15 {r['w8a8_a15_ms']:.3f} ms rel {r['w8a8_a15_rel']:.4f} | fp16 {r['fp16_ms']:.3f} ms rel {r['fp16_rel']:.4f} | thr {r['threshold']:.4f}")
