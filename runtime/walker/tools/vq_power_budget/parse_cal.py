#!/usr/bin/env python3
"""vq-power-budget: calibration runs -> results/cal_runs.json (walker POWER line: idle and window W; job rates from the
table; the INA232 time series mean over the walker's window as a cross-check)."""
import collections, csv, glob, json, os, re, sys, tarfile
W = "/scratch2/dima/power_budget"
sys.path.insert(0, f"{W}/XPU-RT/runtime/walker/tools")
import xw_table as xt  # noqa: E402
KEY = {"v4m3@S": "mpcS", "v4m3@G": "mpcG", "q0@H": "q0", "qh@H": "qh", "clips@H": "clips"}


def rates(table):
    T = xt.read_table(table)
    jobs = collections.Counter()
    seen = set()
    for e in T["ents"]:
        n = T["nodes"][e["node"]]
        k = (e["node"], e["inst"])
        if k in seen:
            continue
        seen.add(k)
        jobs[KEY.get(n["model"], n["model"].split("@")[0])] += 1
    return {k: v * 1e3 / T["hyper_ms"] for k, v in jobs.items()}, T


def psamp_mean(csvp, logp):
    """mean of the INA232 samples inside the walker window (t0_ns of the trace .. + epochs x H)"""
    if not os.path.exists(csvp):
        return None
    return None


def parse(tag, table, xdir):
    log = open(f"{xdir}/out/cal/{tag}.log").read()
    m = re.search(r"POWER idle_W=([\d.]+) window_W=([\d.]+) above_idle_W=([-\d.]+)", log)
    hb = re.search(r"HTPBUSY window_ms=([\d.]+) dsp_ms=([\d.]+) dsp_frac=([\d.]+)", log)
    rt, T = rates(table)
    out = dict(run=tag, table=os.path.basename(table), idle=float(m[1]), window_W=float(m[2]), P=float(m[3]),
               npu_busy=float(hb[3]) if hb else None, window_ms=float(hb[1]) if hb else None, rate=rt)
    # time series: samples between the first trace start and the last trace end
    tr = f"{xdir}/out/cal/{tag}.0.csv"
    ps = f"{xdir}/out/cal/{tag}.psamp.csv"
    if os.path.exists(tr) and os.path.exists(ps):
        s = [int(r["start_ns"]) for r in csv.DictReader(open(tr))]
        e = [int(r["end_ns"]) for r in csv.DictReader(open(tr))]
        a, b = min(s), max(e)
        v = [int(r["power_uW"]) / 1e6 for r in csv.DictReader(open(ps)) if a <= int(r["t_ns"]) <= b]
        pre = [int(r["power_uW"]) / 1e6 for r in csv.DictReader(open(ps)) if int(r["t_ns"]) < a]
        out["psamp_window_W"] = round(sum(v) / len(v), 3) if v else None
        out["psamp_n"] = len(v)
        out["errors"] = len(re.findall(r"rror|WATCHDOG|fail", log))
    return out


if __name__ == "__main__":
    res = []
    for tf in sorted(glob.glob(f"{W}/xfer/c_*.tar")):
        tag = os.path.basename(tf)[:-4]
        xd = f"{W}/xfer/{tag}"
        os.makedirs(xd, exist_ok=True)
        with tarfile.open(tf) as t:
            t.extractall(xd, filter="data")
        if not os.path.exists(f"{xd}/out/cal/{tag}.log"):
            continue
        r = parse(tag, f"{W}/stage/tabs/cal/{tag[2:]}.table", xd)
        res.append(r)
        print(f"{tag:8s} P {r['P']:.3f} idle {r['idle']:.3f} ts {r.get('psamp_window_W')} busy {r['npu_busy']} "
              + " ".join(f"{k}:{v:.1f}" for k, v in sorted(r['rate'].items())))
    json.dump(res, open(f"{W}/results/cal_runs.json", "w"), indent=1)
