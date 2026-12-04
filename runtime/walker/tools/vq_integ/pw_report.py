#!/usr/bin/env python3
"""vq-integ item 3: warm primitive runs: response of the predicted job (end - release) per run, warm entries' own span,
board power (window / idle) and energy per period above idle."""
import os
STUDY_ROOT = os.environ.get("XPURT_STUDY_ROOT", os.path.expanduser("~/xpurt_studies"))  # study work folders, outside the repo
import collections
import re
import statistics as st
import sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))                  # runtime/walker/tools
import xw_table as xt  # noqa: E402
W = f"{STUDY_ROOT}/vq_integ"
for name, tb in [a.split(":") for a in sys.argv[1:]]:
    T = xt.read_table(f"{W}/tabs/pw/{tb}.table")
    H = T["hyper_ms"]; warm = T["warm"]
    nodes = [n["name"] for n in T["nodes"]]
    byid = {e["id"]: e for e in T["ents"]}
    R = collections.defaultdict(list)
    for r in xt.trace_rows(f"{W}/out/pw/pw_{name}.0.csv"):
        g = int(r["epoch"])
        if g < warm:
            continue
        e = byid[int(r["entry"])]
        R[nodes[e["node"]]].append((int(r["end_ns"]) - int(r["t0_ns"])) / 1e6 - g * H - e["rel"])
    log = open(f"{W}/out/pw/pw_{name}.log").read()
    pw = re.search(r"POWER idle_W=([\d.]+) window_W=([\d.]+)", log)
    s = " ".join(f"{n}: n {len(v)} p50 {st.median(v):.3f} p90 {sorted(v)[int(.9*(len(v)-1))]:.3f} max {max(v):.3f}" for n, v in R.items())
    e = f"window {pw[2]} W idle {pw[1]} W, above idle {(float(pw[2]) - float(pw[1])) * H:.1f} mJ/period" if pw else ""
    print(f"{name} ({tb}, H {H:g} ms): {s} | {e}")
