#!/usr/bin/env python3
"""vsros_sweep K3: metric A per run for both arms and the cell ratio (PREDECLARE).

  analyze.py <results/<cell>> <spec.json>      -> <cell>/summary.json

A = max(end over the aperiodic networks' dispatches / instances) - min(start over all), ms (rdtime 24 MHz).
XPU-RT arm (xpurt/r<i>.trace.bin + r<i>.stdout, static walker, first cycle); ROS 2 arm (ros/r<i>.trace.txt).
Also: periodic delivered / declared, periodic misses (end > release + window), max_abs_err of every network.
Runs with an r<i>.overlap marker are excluded. Ratio = median A(ros) / median A(xpurt); 95 % percentile bootstrap.
"""
import glob, json, os, re, struct, sys
import numpy as np
TPS = 24e6
U64 = np.iinfo(np.uint64).max


def walker(prefix, spec):
    raw = open(prefix + ".trace.bin", "rb").read()
    magic, cycles, n_ent, cyc_ticks = struct.unpack_from("<4Q", raw, 0)
    arr = np.frombuffer(raw, dtype=[("s", "<u8"), ("e", "<u8"), ("cpu", "<i4"), ("pad", "<i4")], offset=32).reshape(cycles, n_ent)
    txt = open(prefix + ".stdout", errors="replace").read()
    blk = txt.split("=== MODELBLASTER_XPURT_TRACE_BEGIN ===")[1].split("=== MODELBLASTER_XPURT_TRACE_END ===")[0].strip().split("\n")
    hdr = blk[0].split(","); rows = [dict(zip(hdr, l.split(","))) for l in blk[1:]]
    c = arr[0]; ok = (c["s"] != U64) & (c["e"] != U64)
    t0 = c["s"][ok].min()
    aper = {n for n, v in spec["networks"].items() if "period" not in v}
    ends = [c["e"][i] for i, r in enumerate(rows) if ok[i] and r["network"] in aper and int(r["dispatch_id"]) >= 0]
    A = (max(ends) - t0) / TPS * 1e3
    # periodic: per instance done = max end; release = t_run0 + k*T (walker gates: first dispatch start >= table start)
    miss, deliv, decl = 0, 0, 0
    for n, v in spec["networks"].items():
        if n in aper: continue
        K = v["num_instances"]; decl += K
        for k in range(K):
            idx = [i for i, r in enumerate(rows) if r["network"] == n and int(r["instance"]) == k and int(r["dispatch_id"]) >= 0]
            if idx and all(ok[i] for i in idx):
                deliv += 1
                done = max(c["e"][i] for i in idx)
                if (done - t0) / TPS * 1e3 > k * v["period"] + v["window_duration"] + 1e-6: miss += 1
    errs = {m.group(1): float(m.group(2)) for m in re.finditer(r"VERIFY \[([^\]]+)\] === max_abs_err=([0-9.eE+-]+)", txt)}
    return dict(A=A, miss=miss, delivered=deliv, declared=decl, verify=errs)


def ros(prefix, spec):
    t0 = None; inst = []; ver = {}
    for l in open(prefix + ".trace.txt"):
        x = l.split()
        if x[0] == "t0": t0 = int(x[1])
        elif x[0] == "inst": inst.append((x[1], int(x[2]), int(x[3]), int(x[4]), int(x[5])))
        elif x[0] == "verify": ver[x[1]] = float(x[2])
    aper = {n for n, v in spec["networks"].items() if "period" not in v}
    st = min(s for _, _, _, s, _ in inst if s > 0)
    A = (max(e for n, _, _, _, e in inst if n in aper) - st) / TPS * 1e3
    miss = deliv = decl = 0
    for n, k, rel, s, e in inst:
        if n in aper: continue
        decl += 1
        if e > 0:
            deliv += 1
            if (e - rel) / TPS * 1e3 > spec["networks"][n]["window_duration"] + 1e-6: miss += 1
    return dict(A=A, miss=miss, delivered=deliv, declared=decl, verify=ver)


def boot(a, b, n=10000, seed=0):
    rng = np.random.default_rng(seed); a = np.array(a); b = np.array(b)
    r = [np.median(rng.choice(a, len(a))) / np.median(rng.choice(b, len(b))) for _ in range(n)]
    return float(np.percentile(r, 2.5)), float(np.percentile(r, 97.5))


def main():
    d, spec = sys.argv[1], json.load(open(sys.argv[2]))
    out = {}
    for arm, fn, pat in (("xpurt", walker, "r*.trace.bin"), ("xpcp", walker, "r*.trace.bin"), ("ros", ros, "r*.trace.txt")):
        runs = []
        for f in sorted(glob.glob(f"{d}/{arm}/{pat}")):
            p = f.rsplit(".trace", 1)[0]
            if os.path.exists(p + ".overlap"): continue
            try: runs.append(dict(run=os.path.basename(p), **fn(p, spec)))
            except Exception as e: runs.append(dict(run=os.path.basename(p), error=repr(e)))
        out[arm] = runs
    ax = [r["A"] for r in out["xpurt"] if "A" in r]; ar = [r["A"] for r in out["ros"] if "A" in r]
    if ax and ar:
        out["ratio"] = float(np.median(ar) / np.median(ax)); out["ci"] = boot(ar, ax)
        out["a_ros_med"] = float(np.median(ar)); out["a_xpurt_med"] = float(np.median(ax))
    out["n_xpurt"], out["n_ros"] = len(ax), len(ar)
    if ar: out["a_ros_med"] = float(np.median(ar))
    ac = [r["A"] for r in out["xpcp"] if "A" in r]
    if ac and ar:
        out["ratio_cpsat"] = float(np.median(ar) / np.median(ac)); out["ci_cpsat"] = boot(ar, ac)
        out["a_xpcp_med"] = float(np.median(ac))
    out["n_xpcp"] = len(ac)
    json.dump(out, open(f"{d}/summary.json", "w"), indent=1)
    print(os.path.basename(d.rstrip("/")), {k: out.get(k) for k in ("ratio", "ci", "ratio_cpsat", "ci_cpsat", "a_ros_med", "a_xpurt_med", "a_xpcp_med", "n_ros", "n_xpurt", "n_xpcp")})


if __name__ == "__main__":
    main()
