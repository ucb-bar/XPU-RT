#!/usr/bin/env python3
"""power-pareto: peak vs mean board power per mode table, from the INA232 time series of existing board runs (case-tables
s_* sets: E / V / G / X and +C tables; power-budget scenario runs r_*: E / V / G / C tables).

Resolution: the INA232 hwmon updates about every 35 ms (update_interval 35, read-only) and quantises to 40 mW; psamp
reads it every 20 ms. A "peak" here is therefore the largest ~35 ms average, not an instantaneous dispatch peak:
single dispatches shorter than ~35 ms (student 0.9 ms, CLIPSeg groups ~1 ms) are averaged with their neighbours.
Reported per phase (first 0.3 s of each phase dropped): mean, p95 / p99 / max of the 20 ms samples (each sample = one
meter window), and the max of the rolling 100 ms / 200 ms / 1 s means, all above the run's idle reading (--power 1).
Single samples are not interpreted alone: p99 and the 100 ms rolling max are the robust peak figures.
  peak_power.py -> results/peak_power.json, results/peak_power.md"""
import csv, glob, json, os, re, statistics
import numpy as np

W = "/scratch2/dima/power_pareto"
CT = "/scratch2/dima/case_study/tables"
PB = "/scratch2/dima/power_budget"


def series(psamp):
    a = np.array([(int(r["t_ns"]), int(r["power_uW"]) / 1e6) for r in csv.DictReader(open(psamp))])
    return a


def roll_max(t, p, win_s):
    """max over windows of the time-weighted mean of samples in [t, t + win)"""
    best, j, s = -1e9, 0, 0.0
    n = len(t)
    if n == 0:
        return None
    c = np.concatenate([[0.0], np.cumsum(p)])
    for i in range(n):
        while j < n and t[j] < t[i] + win_s * 1e9:
            j += 1
        if t[j - 1] - t[i] < 0.8 * win_s * 1e9:
            continue
        best = max(best, (c[j] - c[i]) / (j - i))
    return None if best == -1e9 else float(best)


def phases_from(log, seq, names):
    eps = [(int(m[1]), int(m[2]), int(m[3])) for m in re.finditer(r"MODEEP (\d+) mode=(\d+) base_ns=(\d+)", log)]
    m = re.search(r"RESULT modes .* end_ns=(\d+)", log)
    end = int(m[1]) if m else None
    base = {g: b for g, _, b in eps}
    out, g = [], 0
    for item in seq.split(","):
        ti, n = map(int, item.split(":"))
        g0, g1 = g, g + n
        g = g1
        if g0 not in base:
            continue
        t1 = base.get(g1, end)
        if t1 is None:
            continue
        out.append((names[ti], base[g0], t1))
    return out


def stats(S, t0, t1, idle):
    v = S[(S[:, 0] >= t0 + 0.3e9) & (S[:, 0] < t1)]
    if len(v) < 20:
        return None
    t, p = v[:, 0], v[:, 1] - idle
    return dict(dur_s=round((t1 - t0) / 1e9, 2), n=len(v), mean=float(p.mean()), p95=float(np.percentile(p, 95)),
                p99=float(np.percentile(p, 99)), max=float(p.max()), roll100=roll_max(t, p, 0.1), roll200=roll_max(t, p, 0.2),
                roll1s=roll_max(t, p, 1.0))


def case_runs():
    rows = []
    for d in sorted(glob.glob(f"{CT}/xfer/s_*_r*/out/run")):
        tag = d.split("/")[-3]
        st = tag.rsplit("_r", 1)[0]
        seq = json.load(open(f"{CT}/stage/tabs/{st}/seq.json"))
        log = open(f"{d}/{tag}.log").read()
        idle = float(re.search(r"POWER idle_W=([\d.]+)", log)[1])
        S = series(f"{d}/{tag}.psamp.csv")
        names = [t.replace(".table", "") for t in seq["tables"]]
        for name, t0, t1 in phases_from(log, seq["seq"], names):
            s = stats(S, t0, t1, idle)
            if s:
                rows.append(dict(src="case-tables", run=tag, table=name, mode=name.split("_")[0], idle_W=idle, **s))
    return rows


def pb_runs():
    rows = []
    for d in sorted(glob.glob(f"{PB}/xfer/r_*/out/run")):
        tag = d.split("/")[-3]
        bat = open(f"{PB}/batch/{tag}.batch").read() if os.path.exists(f"{PB}/batch/{tag}.batch") else ""
        m = re.search(r"--tables (\S+) .*--mode-seq (\S+)", bat)
        if not m:
            continue
        tb = re.search(r"TB=(\S+)", bat)
        tabs = (tb[1] if (tb and m[1].startswith("$TB")) else m[1]).split(",")
        names = [os.path.basename(t).replace(".table", "") for t in tabs]
        log = open(f"{d}/{tag}.log").read()
        im = re.search(r"POWER idle_W=([\d.]+)", log)
        if not im or not os.path.exists(f"{d}/{tag}.psamp.csv"):
            continue
        idle = float(im[1])
        S = series(f"{d}/{tag}.psamp.csv")
        for name, t0, t1 in phases_from(log, m[2], names):
            s = stats(S, t0, t1, idle)
            if s:
                rows.append(dict(src="power-budget", run=tag, table=name, mode=name[0], idle_W=idle, **s))
    return rows


def main():
    rows = case_runs() + pb_runs()
    json.dump(rows, open(f"{W}/results/peak_power.json", "w"), indent=1)
    # aggregate per (src, table): medians over phases / runs
    agg = {}
    for r in rows:
        agg.setdefault((r["src"], r["table"]), []).append(r)
    L = ["| source | table | phases | mean W | p95 W | p99 W | max 35 ms sample W | max 100 ms mean W | max 200 ms mean W | max 1 s mean W | p99 / mean | (max 100 ms - mean) W |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    out = []
    for (src, tb), rr in sorted(agg.items()):
        f = lambda k: statistics.median([x[k] for x in rr if x[k] is not None])
        o = dict(src=src, table=tb, n=len(rr), mean=f("mean"), p95=f("p95"), p99=f("p99"), max=f("max"), roll100=f("roll100"),
                 roll200=f("roll200"), roll1s=f("roll1s"))
        out.append(o)
        L.append(f"| {src} | {tb} | {len(rr)} | {o['mean']:.2f} | {o['p95']:.2f} | {o['p99']:.2f} | {o['max']:.2f} | {o['roll100']:.2f} | "
                 f"{o['roll200']:.2f} | {o['roll1s']:.2f} | {o['p99'] / o['mean']:.2f} | {o['roll100'] - o['mean']:+.2f} |")
    json.dump(out, open(f"{W}/results/peak_power_agg.json", "w"), indent=1)
    hdr = ("Peak vs mean board power above idle per table (medians over phases). INA232 updates every ~35 ms, 40 mW steps, "
           "sampled every 20 ms: peaks are ~35 ms averages, not dispatch-level peaks. First 0.3 s of each phase dropped.\n\n")
    open(f"{W}/results/peak_power.md", "w").write(hdr + "\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
