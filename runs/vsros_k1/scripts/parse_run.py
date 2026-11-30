#!/usr/bin/env python3
"""Parse one K1 run stdout (either arm) into a JSON line.
  parse_run.py <spec.json> <arm xpurt|ros> <stdout> [rep] [cell]
Metric A (k1_hetero/parse_board.py, k1_joint/parse_A.py): max(end over APERIODIC rows)
- min(start over ALL rows). APERIODIC = spec networks with no 'period'.
XPU-RT: rdtime cycles @ 24 MHz (actual_start_cycles / actual_end_cycles). ROS: ns from t0.
Periodic delivery = distinct instances with a full set of rows; misses = instances whose last
end > base + k*period + window, base = min start over all rows (the run's t0 within one tick)."""
import csv, io, json, re, sys, collections
spec_p, arm, out_p = sys.argv[1:4]
rep = sys.argv[4] if len(sys.argv) > 4 else ""
cell = sys.argv[5] if len(sys.argv) > 5 else ""
spec = json.load(open(spec_p))["networks"]
ape = {n for n, v in spec.items() if "period" not in v}
txt = open(out_p, errors="replace").read()
res = {"cell": cell, "arm": arm, "rep": rep, "ok": False}
if arm in ("xpurt", "cpsat", "cpsatl"):
    m = re.search(r"MODELBLASTER_XPURT_TRACE_BEGIN[^\n]*\n(.*?)\n[^\n]*MODELBLASTER_XPURT_TRACE_END", txt, re.S)
    if not m:
        res["why"] = "no trace"; print(json.dumps(res)); sys.exit(0)
    rows = list(csv.DictReader(io.StringIO(m.group(1))))
    S, E, scale = "actual_start_cycles", "actual_end_cycles", 1e-6  # POSIX walker: k_cycle_get_64 = CLOCK_MONOTONIC_RAW ns (runtime/mb_posix.h)
    _tps = re.search(r"ticks_per_sec=(\d+)", txt)   # A16 static walker: rdtime ticks (K1: 24 MHz), stated in its stdout
    if _tps:
        scale = 1e3 / float(_tps.group(1))
else:  # ros / rosdef
    m = re.search(r"ROS_TRACE_BEGIN\n(.*?)\nROS_TRACE_END", txt, re.S)
    if not m:
        res["why"] = "no trace"; print(json.dumps(res)); sys.exit(0)
    rows = list(csv.DictReader(io.StringIO(m.group(1))))
    S, E, scale = "start_ns", "end_ns", 1e-6
for r in rows:
    r[S] = int(r[S]); r[E] = int(r[E])
rows = [r for r in rows if not (r[S] == 0 and r[E] == 0)]
if not rows:
    res["why"] = "empty trace"; print(json.dumps(res)); sys.exit(0)
t0 = min(r[S] for r in rows)
apr = [r for r in rows if r["network"] in ape]
if not apr:
    res["why"] = "no aperiodic rows"; print(json.dumps(res)); sys.exit(0)
res["A_ms"] = (max(r[E] for r in apr) - t0) * scale
res["rows"] = len(rows)
per = collections.defaultdict(lambda: collections.defaultdict(list))
for r in rows:
    per[r["network"]][int(r["instance"])].append(r)
deliv, misses = {}, {}
for n, v in spec.items():
    if "period" not in v:
        continue
    P = float(v["period"]); Wd = float(v.get("window_duration", P))
    insts = per.get(n, {})
    deliv[n] = [len(insts), int(v.get("num_instances", 1))]
    # declared instances absent from the trace although released before this run's A
    # (an absent instance released after A is the solver's prune_periodic trim: it cannot affect A)
    lost = [k for k in range(int(v.get("num_instances", 1))) if k not in insts and k * P < res["A_ms"]]
    if lost:
        res.setdefault("absent_before_A", {})[n] = lost
    mcount = 0
    for k, rr in insts.items():
        end_ms = (max(x[E] for x in rr) - t0) * scale
        if end_ms > k * P + Wd + 1e-9:
            mcount += 1
    misses[n] = mcount
res["delivered"] = deliv
res["misses"] = misses
if arm in ("ros", "rosdef", "rostuned"):
    errs = {k: int(v) for k, v in re.findall(r"MODELBLASTER_VERIFY \[(\w+)\][^\n]*?max_abs_err=(\d+)", txt)}
    for k, v, rl in re.findall(r"MODELBLASTER_VERIFY_F32 \[(\w+)\] === max_abs_err=(\S+) rel_l2=(\S+)", txt):
        errs[k] = float(v); res.setdefault("rel_l2", {})[k] = float(rl)   # A13a fp32 network
else:
    # The walker prints no golden check: the full output when <= 64 values, else 16 samples +
    # sum/abs_sum/min/max. Compare with the build's test_golden.bin (int8): max_abs_err over what
    # is printed; a summary mismatch is reported as max_abs_err = -1 (unknown, != golden).
    import os, numpy as np
    gdir = os.path.join("/scratch2/dima/vsros_sweep/k1/bins", cell, "golden")
    errs = {}
    for net, blk in re.findall(r"MODELBLASTER_OUTPUT_BEGIN \[(\w+)\] ===\n(.*?)=== MODELBLASTER_OUTPUT_END", txt, re.S):
        gp = os.path.join(gdir, net + ".bin")
        if not os.path.exists(gp):
            errs[net] = -2; continue
        g = np.fromfile(gp, dtype=np.int8).astype(np.int64)
        nvals = int(re.search(r"OUTPUT_SAMPLED size=(\d+)", blk).group(1)) if "OUTPUT_SAMPLED" in blk else len(blk.split())
        f32 = os.path.getsize(gp) == 4 * nvals   # A13a: fp32 golden
        if f32:
            g = np.fromfile(gp, dtype=np.float32).astype(np.float64)
        if "OUTPUT_SAMPLED" not in blk:
            v = np.array([float(x) for x in blk.split()], dtype=float)
            e = np.max(np.abs(v[:len(g)] - g[:len(v)])) if len(v) else -2
            errs[net] = float(e) if f32 else int(e)
            if f32 and len(v):
                res.setdefault("rel_l2", {})[net] = float(np.linalg.norm(v[:len(g)] - g[:len(v)]) / (np.linalg.norm(g[:len(v)]) or 1))
        else:
            smp = [(int(i), float(v)) for i, v in re.findall(r"\[(\d+)\] (\S+)", blk)]
            e = max(abs(v - g[i]) for i, v in smp)
            m = re.search(r"sum=(\S+) abs_sum=(\S+) min=(\S+) max=(\S+)", blk)
            want = ("%.6g" % g.sum(), "%.6g" % np.abs(g).sum(), "%.6g" % g.min(), "%.6g" % g.max())
            errs[net] = int(e) if (m and m.groups() == want) else -1
res["max_abs_err"] = errs
if arm in ("ros", "rosdef", "rostuned"):
    mm = re.search(r"METRIC_A_NS (-?\d+)", txt)
    res["A_ms_inbinary"] = int(mm.group(1)) * 1e-6 if mm else None
if arm in ("ros", "rosdef", "rostuned"):
    res["affinity"] = sorted({(r, c) for r, c in re.findall(r"=== AFFINITY tid=\d+ name=\S+ role=(\S+) cpus_allowed=(\S+) ===", txt) if r != "other"})
    t = re.search(r"=== THREADS total=(\d+) executor_threads=(\d+)", txt)
    res["threads"] = [int(t.group(1)), int(t.group(2))] if t else None
    res["pools"] = dict(re.findall(r"=== POOL \[(\w+)\] width=\d+ threads=(\d+) ===", txt))
    res["cpus_used"] = dict(re.findall(r"=== CPUS \[(\w+)\] hart_arg=-?\d+ ([^=]*) ===", txt))
res["ok"] = True
print(json.dumps(res))
