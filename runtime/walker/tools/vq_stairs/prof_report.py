#!/usr/bin/env python3
"""vq-stairs-port: in-walker profile numbers from the gen_prof.py tables' traces (TRACE_DIR/<table>.0.csv per table run,
or one run with all tables: <prefix>.<i>.csv in --tables order): per table, the model's response (end of its last unit -
release) median / p99 over the measured epochs, misses, and exec span (start -> end).
  prof_report.py RUN_PREFIX LIST.txt OUT.json  -> prints a table and writes OUT.json"""
import json
import statistics as st
import sys
sys.path.insert(0, "/scratch2/dima/vq_stairs_port/xpurt/runtime/walker/tools")
import xw_table as xt  # noqa: E402
W = "/scratch2/dima/vq_stairs_port"
pre, lst, oj = sys.argv[1], sys.argv[2], sys.argv[3]
tabs = open(lst).read().strip().split(",")
out = {}
for i, t in enumerate(tabs):
    T = xt.read_table(f"{W}/{t}")
    try:
        rows = xt.trace_rows(f"{pre}.{i}.csv")
    except FileNotFoundError:
        continue
    H = float(T.get("hyper_ms", 0.0))
    ex, rs = [], []
    for r in rows:
        if int(r["status"]) != 0 or int(r["epoch"]) < T["warm"]:
            continue
        ex.append((int(r["end_ns"]) - int(r["start_ns"])) / 1e6)
        if H > 0:          # released: response = end - (t0 + epoch H) (one root entry at rel 0)
            rs.append((int(r["end_ns"]) - int(r["t0_ns"])) / 1e6 - int(r["epoch"]) * H)
    q = lambda v, p: sorted(v)[min(len(v) - 1, int(p * (len(v) - 1) + 0.5))] if v else None
    name = t.split("/")[-1][:-4]
    out[name] = {"n": len(ex), "exec_p50": round(st.median(ex), 3) if ex else None, "exec_p99": q(ex, 0.99) and round(q(ex, 0.99), 3),
                 "resp_p50": round(st.median(rs), 3) if rs else None, "resp_p99": q(rs, 0.99) and round(q(rs, 0.99), 3),
                 "misses": sum(1 for x in rs if x > H) if rs else None}
    print(f"{name:16s} n {len(ex):4d}  exec p50 {out[name]['exec_p50']}  p99 {out[name]['exec_p99']}  resp p50 {out[name]['resp_p50']}  p99 {out[name]['resp_p99']}  misses {out[name]['misses']}")
json.dump(out, open(oj, "w"), indent=1)
