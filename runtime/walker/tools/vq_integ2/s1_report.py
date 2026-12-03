#!/usr/bin/env python3
"""vq-integ scenario-1 mode runs: switch cost. Per mode and node: response (end of the job's last group - its release
base(g) + rel) in steady epochs (>= 2 after a switch into the mode) vs the first epoch after a switch; latch lead
(base - latch time); release lag of the epoch's first gated root (start - gate) at switch vs steady epochs; board power.
  s1_report.py RUN_PREFIX ..."""
import collections
import json
import re
import statistics as st
import sys
sys.path.insert(0, "/scratch2/dima/vq_integ2/XPU-RT/runtime/walker/tools")
import xw_table as xt  # noqa: E402
W = "/scratch2/dima/vq_integ2"
import os
TD = None
TABC = {}
res = {}
for pre in sys.argv[1:]:
    TD = pre.split("_")[1]            # vq-integ2: m_<tables>_<arm>
    TABS = TABC.setdefault(TD, [xt.read_table(f"{W}/tabs/{TD}/M{i}.table") for i in range(4)])
    log = open(f"{W}/out/s1/{pre}.log").read()
    ep = {}
    for m in re.finditer(r"MODEEP (\d+) mode=(\d+) base_ns=(\d+) latch_ns=(\d+)", log):
        ep[int(m[1])] = (int(m[2]), int(m[3]), int(m[4]))
    E = len(ep)
    since = {}
    for g in range(E):
        since[g] = 0 if g == 0 or ep[g][0] != ep[g - 1][0] else since[g - 1] + 1
    resp = collections.defaultdict(lambda: {"first": [], "steady": []})
    lag = {"switch": [], "steady": []}
    for t in range(4):
        T = TABS[t]
        nodes = [n["name"] for n in T["nodes"]]
        last = collections.defaultdict(int)
        for e in T["ents"]:
            last[(e["node"], e["inst"])] = max(last[(e["node"], e["inst"])], e["group"])
        byid = {e["id"]: e for e in T["ents"]}
        try:
            rows = xt.trace_rows(f"{W}/out/s1/{pre}.{t}.csv")
        except FileNotFoundError:
            continue
        firstroot = {}
        for r in rows:
            g, e = int(r["epoch"]), byid[int(r["entry"])]
            if int(r["status"]) != 0:
                continue
            if e["root"]:
                l = (int(r["start_ns"]) - ep[g][1]) / 1e6 - e["start"]
                if g not in firstroot or e["start"] < firstroot[g][0]:
                    firstroot[g] = (e["start"], l)
            if e["group"] == last[(e["node"], e["inst"])]:
                rsp = (int(r["end_ns"]) - ep[g][1]) / 1e6 - e["rel"]
                key = (f"M{t}", nodes[e["node"]])
                if since[g] == 0 and g > 0:
                    if e["inst"] == 0:
                        resp[key]["first"].append(rsp)
                elif since[g] >= 2:
                    resp[key]["steady"].append(rsp)
        for g, (_, l) in firstroot.items():
            (lag["switch"] if since[g] == 0 and g > 0 else lag["steady"]).append(l)
    lead = [(ep[g][1] - ep[g][2]) / 1e6 for g in range(1, E) if ep[g][0] != ep[g - 1][0]]
    pw = re.search(r"POWER idle_W=([\d.]+) window_W=([\d.]+)", log)
    out = {"switches": len(lead), "latch_lead_ms_median": round(st.median(lead), 3) if lead else None,
           "first_root_lag_ms": {k: (round(st.median(v), 3), round(max(v), 3)) for k, v in lag.items() if v},
           "power_W": (float(pw[1]), float(pw[2])) if pw else None, "resp": {}}
    for (m, n), d in sorted(resp.items()):
        s, f = d["steady"], d["first"]
        dl = {"stu": 20.0, "map": 100.0, "mpc": 100.0 if m == "M1" else 20.0}[n]
        out["resp"][f"{m}.{n}"] = {"misses": sum(x > dl for x in s + f), "n": len(s) + len(f), "max": round(max(s + f), 3),
                                   "steady_median": round(st.median(s), 3) if s else None, "steady_p90": round(sorted(s)[int(.9 * (len(s) - 1))], 3) if s else None,
                                   "first_after_switch": [round(x, 3) for x in f], "first_median": round(st.median(f), 3) if f else None,
                                   "ratio": round(st.median(f) / st.median(s), 2) if s and f else None}
    res[pre] = out
    print(pre, json.dumps({k: v for k, v in out.items() if k != "resp"}))
    for k, v in out["resp"].items():
        print("   ", k, "steady", v["steady_median"], "first", v["first_median"], "ratio", v["ratio"], "n_first", len(v["first_after_switch"]), "misses", v["misses"], "/", v["n"], "max", v["max"])
json.dump(res, open(f"{W}/results/modes_i4.json", "w"), indent=1)
