#!/usr/bin/env python3
"""vq-integ: SmolVLA chunk response per release phase (chunk 0 at 7 ms = just after a frame release, chunk 1 at 253 ms =
53 ms into a frame) in the language-event runs. ev_phase.py ARM ... (out/ev/ev_<ARM>_r*.0.csv, tabs/ev/<ARM>_single.table)"""
import os
STUDY_ROOT = os.environ.get("XPURT_STUDY_ROOT", os.path.expanduser("~/xpurt_studies"))  # study work folders, outside the repo
import glob
import statistics as st
import sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))                  # runtime/walker/tools
import xw_table as xt  # noqa: E402
W = f"{STUDY_ROOT}/vq_integ"
for arm in sys.argv[1:]:
    T = xt.read_table(f"{W}/tabs/ev/{arm}_single.table")
    H = T["hyper_ms"]; warm = T["warm"]
    nodes = [n["name"] for n in T["nodes"]]
    sv = nodes.index("svla")
    last = {}
    rel = {}
    for e in T["ents"]:
        if e["node"] == sv:
            last[e["inst"]] = max(last.get(e["inst"], -1), e["group"]); rel[e["inst"]] = e["rel"]
    byid = {e["id"]: e for e in T["ents"]}
    R = {0: [], 1: []}
    for tr in sorted(glob.glob(f"{W}/out/ev/ev_{arm}_r*.0.csv")):
        for r in xt.trace_rows(tr):
            e = byid[int(r["entry"])]
            g = int(r["epoch"])
            if e["node"] != sv or g < warm or e["group"] != last[e["inst"]]:
                continue
            R[e["inst"]].append((int(r["end_ns"]) - int(r["t0_ns"])) / 1e6 - g * H - rel[e["inst"]])
    allr = R[0] + R[1]
    print(f"{arm}: release 7 ms: median {st.median(R[0]):.1f} max {max(R[0]):.1f} (n {len(R[0])}); release 253 ms: median {st.median(R[1]):.1f} max {max(R[1]):.1f}; "
          f"mean over both phases {st.mean(allr):.1f} ms")
