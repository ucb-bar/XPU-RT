#!/usr/bin/env python3
"""Schedule-level prediction error: per node response p99 and missed-or-dropped % of the k3_mmkopt walker arms
(W-iso / W-int shed FIFO, median of 3 board runs) vs
  - the solver's own table (planned start + planned duration; W-int = the fixed point's inflated durations),
  - the memctn re-timing (nominal) of the same table.
Also, after the campaign, the W-mc arm (own tables) with --own.
  predval.py [--own] [--json results/predval.json]
"""
import argparse
import json
import statistics
import sys

import numpy as np

sys.path.insert(0, "/scratch2/dima/xpurt_memctn/scripts")
sys.path.insert(0, "/scratch2/dima/xpurt_memctn/XPU-RT/scripts")
import memctn_retime as R  # noqa: E402
from report import runs  # noqa: E402

K = "/scratch2/dima/k3_mmkopt/work"
W = "/scratch2/dima/xpurt_memctn/work"
P = f"{W}/mcm_params.json"


def planned(sched, spec):
    S = json.load(open(spec))
    D = json.load(open(sched))["dispatches"]
    out = {}
    for k, v in D.items():
        job = v["job_name"]
        net = job.rstrip("0123456789")
        kinst = int(job[len(net):] or 0)
        nw = S["networks"][net]
        rel = kinst * float(nw["period"])
        e = float(v["start_time"]) + float(v["duration"])
        out.setdefault(net, {}).setdefault(kinst, [rel, rel + float(nw.get("window_duration", nw["period"])), 0.0])
        out[net][kinst][2] = max(out[net][kinst][2], e)
    res = {}
    for net, d in out.items():
        r = [e - rel for rel, _dl, e in d.values()]
        miss = 100.0 * sum(1 for rel, dl, e in d.values() if e > dl + 1e-6) / len(d)
        res[net] = dict(miss_or_drop_pct=round(miss, 1), resp_p99=round(float(np.percentile(r, 99)), 1))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--own", action="store_true")
    ap.add_argument("--json")
    A = ap.parse_args()
    cases = []
    for sr in ["Ad", "Bd", "C2d", "Ar", "Br", "C2r"]:
        spec = f"{K}/specs/g_{sr}.json"
        for tag, sched, pat in (("iso", f"{K}/sched/iso_{sr}.json", f"{K}/res/w_{sr}_fiso1_*.json"),
                                ("int", f"{K}/sched/int_{sr}.json", f"{K}/res/w_{sr}_fint1_*.json"),
                                ("int_rerun", f"{K}/sched/int_{sr}.json", f"{W}/res/w_{sr}_fint1_*.json"),
                                ("mc", f"{W}/sched/mc2rt_{sr}.json", f"{W}/res/w_{sr}_fmc1_*.json")):
            if tag in ("int_rerun", "mc") and not A.own:
                continue
            rs = runs(pat)
            if not rs:
                continue
            pl = planned(sched, spec)
            rt, *_ = R.run(sched, spec, P, f"{K}/profile_iso.json")
            for net in pl:
                v = [r["nodes"][net] for r in rs if net in r["nodes"]]
                bm = statistics.median(x["miss_or_drop_pct"] for x in v)
                p99s = [x["resp_ms_p99"] for x in v if x.get("resp_ms_p99") is not None]
                bp = statistics.median(p99s) if p99s else None
                cases.append(dict(sr=sr, arm=tag, node=net, board_miss=bm, board_p99=bp,
                                  table_miss=pl[net]["miss_or_drop_pct"], table_p99=pl[net]["resp_p99"],
                                  mcm_miss=rt[net]["miss_or_drop_pct"], mcm_p99=rt[net]["resp_p99"]))
    def err(key, ref, rel=False):
        e = []
        for c in cases:
            if c[key] is None or c[ref] is None:
                continue
            e.append((c[key] - c[ref]) / c[ref] if rel else c[key] - c[ref])
        e = np.array(e)
        return dict(n=len(e), mae=round(float(np.mean(np.abs(e))), 3), bias=round(float(np.mean(e)), 3),
                    max=round(float(np.max(np.abs(e))), 3))
    summ = {"p99_rel_err": {"table": err("table_p99", "board_p99", True), "mcm": err("mcm_p99", "board_p99", True)},
            "miss_pp_err": {"table": err("table_miss", "board_miss"), "mcm": err("mcm_miss", "board_miss")}}
    for c in cases:
        print(c)
    print(json.dumps(summ, indent=1))
    if A.json:
        json.dump({"cases": cases, "summary": summ}, open(A.json, "w"), indent=1)


if __name__ == "__main__":
    main()
