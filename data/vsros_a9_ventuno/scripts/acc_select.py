#!/usr/bin/env python3
"""A9 VENTUNO steps 2-3: accuracy (rel-L2 vs fp32 PyTorch on the 8 held-out A8 inputs, A7/A8 metric) of every backend
output, byte-exact check status, isolated latency (median of 20 after 5 warm-ups), and the per-network selection.

  acc_select.py BENCH_LOG OUTDIR(board out/ copy) STAGE --csv results/selection_table.csv
Correct (A7 rule): mean rel-L2 <= max(2 x ModelBlaster int8 rel-L2 (A8 recalibrated codegen build, held-out), 0.02),
no NaN/Inf, run rc 0. Selection: fastest correct config; neon configs are b1/b2/b4 (A78C width) and l1/l2/l4 (A55).
"""
import argparse, csv, json, os, re, sys
import numpy as np

A = "/scratch2/dima/vsros_sweep/a9_ventuno"
A8 = "/scratch2/dima/vsros_sweep/a8_recal/acc"
ap = argparse.ArgumentParser()
ap.add_argument("log"); ap.add_argument("outdir"); ap.add_argument("stage"); ap.add_argument("--csv", required=True)
x = ap.parse_args()

bench, check = {}, {}
for line in open(x.log):
    m = re.match(r"BENCH (\S+)\.(\w+)\.(\w+) rc=(\d+) (.*)", line)
    if m:
        net, st, cfg, rc, rest = m.groups()
        lat = re.search(r"wall_ms_median=([\d.]+)", rest)
        cpu = re.search(r"cpu_ops=(\d+)", rest)
        bench[(net, cfg)] = {"rc": int(rc), "lat": float(lat.group(1)) if lat else None,
                             "cpu_ops": int(cpu.group(1)) if cpu else None}
    m = re.match(r"CHECK (\S+)\.(\w+)\.(\w+) rc=(\d+) (.*)", line)
    if m:
        net, st, cfg, rc, rest = m.groups()
        mm = re.search(r"check_mismatches=(\d+)", rest)
        if mm:
            check[(net, cfg)] = f"kern_ref --check mismatches={mm.group(1)}"
        else:
            bad = re.findall(r"mismatches=(\d+)", rest)
            n = re.match(r"(\d+)", rest)
            check[(net, cfg)] = (f"htp --check {n.group(1) if n else '?'} NPU ops, "
                                 f"{'all 0 mismatches' if not any(int(b) for b in bad) else 'MISMATCH'}")


def mb_ref(net):
    for mode in ("new", "old"):
        p = f"{A8}/{net}.{mode}.json"
        if os.path.exists(p):
            d = json.load(open(p))
            return d["rel_l2_mean"], mode
    return None, None


rows = []
nets = sorted({k[0] for k in bench})
for net in nets:
    ref = np.load(f"{A}/builds/{net}/ref.npy")
    mbr, mbmode = mb_ref(net)
    thr = max(2 * mbr, 0.02) if mbr is not None else 0.02
    for (n2, cfg), b in sorted(bench.items()):
        if n2 != net:
            continue
        p = f"{x.outdir}/{net}.{x.stage}.{cfg}.bin"
        rel = mx = None
        nan = None
        if os.path.exists(p) and b["rc"] == 0:
            y = np.fromfile(p, np.float32).astype(np.float64)
            if y.size == ref.size:
                y = y.reshape(ref.shape)
                nan = bool(~np.isfinite(y).all())
                r = [np.linalg.norm(y[i] - ref[i]) / max(np.linalg.norm(ref[i]), 1e-30) for i in range(len(ref))]
                rel, mx = float(np.mean(r)), float(np.abs(y - ref).max())
        ok = b["rc"] == 0 and rel is not None and not nan and rel <= thr
        rows.append({"network": net, "config": cfg, "backend": "neon" if cfg[0] in "bl" else cfg,
                     "latency_ms": b["lat"], "rel_l2_mean": rel, "max_abs": mx, "nan_inf": nan,
                     "mb_int8_rel_l2": mbr, "mb_int8_build": f"A8 {mbmode}" if mbmode else "",
                     "threshold": thr, "correct": ok, "cpu_fallback_ops": b["cpu_ops"],
                     "byte_check": check.get((net, cfg), ""), "selected": False})
sel = {}
for r in rows:
    if r["correct"] and r["latency_ms"] is not None:
        if r["network"] not in sel or r["latency_ms"] < sel[r["network"]]["latency_ms"]:
            sel[r["network"]] = r
for r in sel.values():
    r["selected"] = True
os.makedirs(os.path.dirname(x.csv), exist_ok=True)
with open(x.csv, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
for net in nets:
    s = sel.get(net)
    best = {}
    for r in rows:
        if r["network"] == net:
            best.setdefault(r["backend"], r)
            if r["latency_ms"] is not None and (best[r["backend"]]["latency_ms"] is None or
                                                r["latency_ms"] < best[r["backend"]]["latency_ms"]):
                best[r["backend"]] = r
    print(f"{net:16s} sel={s['config'] if s else 'NONE':5s} " + "  ".join(
        f"{k}:{v['config']} {v['latency_ms']}ms rel={v['rel_l2_mean'] if v['rel_l2_mean'] is None else round(v['rel_l2_mean'], 4)}"
        f"{'' if v['correct'] else '(X)'}" for k, v in best.items()) + f"  thr={rows[0]['threshold'] if False else round(max(2*(mb_ref(net)[0] or 0),0.02),4)}")
