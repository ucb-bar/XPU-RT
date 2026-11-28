#!/usr/bin/env python3
"""Analyse a multi-model smoke run (work/board_runs/<name>/ fetched from the board; metadata work/runs/<name>.json).

Per node: jobs released in the 10 s window, deadline misses (end > nominal release + relative deadline; nominal
release of instance k in hyperperiod n = epoch + n*1000 ms + k*period), response time (end - nominal release)
median / p99 / max; locomotion: start jitter (start - nominal release: sd, max - min) and completion-interval sd;
path age at locomotion start (now - the start of the newest completed ViPlanner job = age of the sensor data
the path was planned from); per-CPU utilisation over the window (/proc/stat).
  anarun.py NAME [NAME ...] [--json OUT]
"""
import csv
import json
import sys

import numpy as np

S = "/scratch2/dima/xpurt_memctn"


def util(d):
    def rd(f):
        out = {}
        for l in open(f):
            p = l.split()
            v = list(map(int, p[1:]))
            out[p[0]] = (sum(v), v[3] + v[4])
        return out
    a, b = rd(f"{d}/stat0"), rd(f"{d}/stat1")
    return {c: round(100.0 * (1 - (b[c][1] - a[c][1]) / max(1, b[c][0] - a[c][0])), 1) for c in a}


def one(name):
    meta = json.load(open(f"{S}/work/runs/{name}.json"))
    d = f"/scratch2/dima/k3_kernopt6/memctn/board_runs/{name}"
    epoch = int(open(f"{d}/epoch").read())
    jobs = {}
    for p in meta["procs"]:
        n, T = p["node"], p["period"]
        off2k = {round(o, 3): k for o, k in zip(p["offsets"], p["inst"])}
        try:
            rows = list(csv.DictReader(open(f"{d}/{p['tag']}.csv")))
        except FileNotFoundError:
            continue
        for r in rows:
            rel, st, en = int(r["release_ns"]), int(r["start_ns"]), int(r["end_ns"])
            t = (rel - epoch) / 1e6
            hyp = int(t // p["hyper"])
            off = round(t - hyp * p["hyper"], 3)
            k = off2k.get(off)
            if k is None:  # rounding: nearest offset
                k = off2k[min(off2k, key=lambda o: abs(o - off))]
            nom = epoch + int((hyp * p["hyper"] + k * T) * 1e6)
            jobs.setdefault(n, []).append((nom, st, en))
    res = {"name": name, "stack": meta["stack"], "arm": meta["arm"], "nodes": {}}
    for n, L in jobs.items():
        L.sort()
        nom = np.array([x[0] for x in L]); st = np.array([x[1] for x in L]); en = np.array([x[2] for x in L])
        D = meta["deadline"][n] * 1e6
        resp = (en - nom) / 1e6
        r = {"jobs": len(L), "misses": int((en - nom > D).sum()), "miss_pct": round(100.0 * (en - nom > D).mean(), 1),
             "resp_ms_med": round(float(np.median(resp)), 2), "resp_ms_p99": round(float(np.percentile(resp, 99)), 2),
             "resp_ms_max": round(float(resp.max()), 2), "exec_ms_med": round(float(np.median((en - st) / 1e6)), 2),
             "exec_ms_p99": round(float(np.percentile((en - st) / 1e6, 99)), 2),
             "exec_over_deadline_pct": round(100.0 * float(((en - st) > D).mean()), 1)}
        if n == "loco":
            lag = (st - nom) / 1e6
            r["start_jitter_ms_sd"] = round(float(lag.std()), 3)
            r["start_jitter_ms_range"] = round(float(lag.max() - lag.min()), 3)
            r["completion_interval_ms_sd"] = round(float(np.diff(np.sort(en)).std() / 1e6), 3)
        res["nodes"][n] = r
    if "loco" in jobs and "viplanner" in jobs:
        vs = sorted(jobs["viplanner"], key=lambda x: x[2])
        vend = np.array([x[2] for x in vs]); vst = np.array([x[1] for x in vs])
        ages = []
        for _, st, _ in jobs["loco"]:
            i = np.searchsorted(vend, st) - 1
            if i >= 0:
                ages.append((st - vst[i]) / 1e6)
        if ages:
            res["path_age_ms"] = {"med": round(float(np.median(ages)), 1), "p99": round(float(np.percentile(ages, 99)), 1),
                                  "max": round(float(max(ages)), 1)}
    res["cpu_util_pct"] = util(d)
    return res


def main():
    av = sys.argv[1:]
    if "--json" in av:
        i = av.index("--json"); av = av[:i] + av[i + 2:]
    names = av
    out = [one(n) for n in names]
    for r in out:
        u = r["cpu_util_pct"]
        print(f"{r['name']}: util X100 {[u[f'cpu{i}'] for i in range(8)]} A100 {[u[f'cpu{i}'] for i in range(8, 16)]}"
              f" path_age {r.get('path_age_ms')}")
        for n, v in r["nodes"].items():
            print(f"   {n:14s} {json.dumps(v)}")
    if "--json" in sys.argv:
        json.dump(out, open(sys.argv[sys.argv.index("--json") + 1], "w"), indent=1)


if __name__ == "__main__":
    main()
