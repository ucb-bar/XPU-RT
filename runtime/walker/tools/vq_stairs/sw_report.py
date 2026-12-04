#!/usr/bin/env python3
"""vq-stairs-port mode runs (blind <-> perceptive student, adapted from vq_integ/s1_report.py): switch cost. Per mode and node: response (end of the job's last group - its release
base(g) + rel) in steady epochs (>= 2 after a switch into the mode) vs the first epoch after a switch; latch lead
(base - latch time); release lag of the epoch's first gated root (start - gate) at switch vs steady epochs; board power.
  sw_report.py RUN_PREFIX ...   (env SWTABS: comma list of the mode tables, default MB,MP; traces out/sw/<prefix>.<i>.csv)"""
import collections
import json
import re
import statistics as st
import sys
sys.path.insert(0, "/scratch2/dima/vq_stairs_port/xpurt/runtime/walker/tools")
import xw_table as xt  # noqa: E402
W = "/scratch2/dima/vq_stairs_port"
import os
TN = os.environ.get("SWTABS", "MB,MP").split(",")
TABS = [xt.read_table(f"{W}/tabs/modes/{n}.table") for n in TN]
res = {}
for pre in sys.argv[1:]:
    log = open(f"{W}/out/sw/{pre}.log").read()
    ep = {}
    for m in re.finditer(r"MODEEP (\d+) mode=(\d+) base_ns=(\d+) latch_ns=(\d+)", log):
        ep[int(m[1])] = (int(m[2]), int(m[3]), int(m[4]))
    E = len(ep)
    since = {}
    for g in range(E):
        since[g] = 0 if g == 0 or ep[g][0] != ep[g - 1][0] else since[g - 1] + 1
    resp = collections.defaultdict(lambda: {"first": [], "steady": []})
    lag = {"switch": [], "steady": []}
    for t in range(len(TN)):
        T = TABS[t]
        nodes = [n["name"] for n in T["nodes"]]
        last = collections.defaultdict(int)
        for e in T["ents"]:
            last[(e["node"], e["inst"])] = max(last[(e["node"], e["inst"])], e["group"])
        byid = {e["id"]: e for e in T["ents"]}
        try:
            rows = xt.trace_rows(f"{W}/out/sw/{pre}.{t}.csv")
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
                key = (TN[t], nodes[e["node"]])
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
        out["resp"][f"{m}.{n}"] = {"steady_median": round(st.median(s), 3) if s else None, "steady_p90": round(sorted(s)[int(.9 * (len(s) - 1))], 3) if s else None,
                                   "first_after_switch": [round(x, 3) for x in f], "first_median": round(st.median(f), 3) if f else None,
                                   "ratio": round(st.median(f) / st.median(s), 2) if s and f else None}
    res[pre] = out
    print(pre, json.dumps({k: v for k, v in out.items() if k != "resp"}))
    for k, v in out["resp"].items():
        print("   ", k, "steady", v["steady_median"], "first", v["first_median"], "ratio", v["ratio"], "n_first", len(v["first_after_switch"]))
json.dump(res, open(f"{W}/results/sw_modes.json", "w"), indent=1)
