#!/usr/bin/env python3
"""Summary of a board A/B (legacy vs canonical walker, interleaved runs) for the cells of one board.

  ab_summary.py BOARD OUT_DIR TABLE_DIR [--cells 3net,control_mix,tight_loop_hot] [--runs 3]
BOARD k1: runs are K1 logs (static walker legacy: MODELBLASTER_XPURT_TRACE; canonical: OUT.0.csv) and outputs are the
MODELBLASTER_VERIFY / OUTPUT blocks; k3 / vq: runs are OUT.0.csv of both walkers and outputs the --dump files.
Run names: <arm>_<cell>_r<i> in OUT_DIR/out/. Table: TABLE_DIR/<cell>.txt (k1), x_<cell>.txt (k3), <cell>.table (vq).
"""
import argparse
import filecmp
import glob
import json
import os
import re
import statistics
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser()
ap.add_argument("board"); ap.add_argument("out"); ap.add_argument("tables")
ap.add_argument("--cells", default="3net,control_mix,tight_loop_hot"); ap.add_argument("--runs", type=int, default=3)
A = ap.parse_args()
O = os.path.join(A.out, "out")
tab = {"k1": "{}.txt", "k3": "x_{}.txt", "vq": "{}.table"}[A.board]


def k1_outputs(log):
    t = open(log, errors="replace").read()
    blocks = re.findall(r"=== MODELBLASTER_OUTPUT_BEGIN \[(\w+)\] ===\n(.*?)=== MODELBLASTER_OUTPUT_END", t, re.S)
    ver = re.findall(r"=== MODELBLASTER_VERIFY \[(\w+)\] === max_abs_err=(\S+)", t)
    return dict(blocks), dict(ver)


report = {}
for c in A.cells.split(","):
    T = os.path.join(A.tables, tab.format(c))
    runs = []
    for i in range(1, A.runs + 1):
        for arm in ("legacy", "canon"):
            n = f"{arm}_{c}_r{i}"
            if A.board == "k1" and arm == "legacy":
                p = os.path.join(O, n + ".log")
                if os.path.exists(p):
                    runs.append((n, "k1log", p))
            else:
                p = os.path.join(O, n + ".0.csv")
                if os.path.exists(p):
                    runs.append((n, "csv", p))
    if not runs:
        print(f"== {c}: no runs"); continue
    js = os.path.join(A.out, f"ab_{c}.json")
    cmd = [sys.executable, os.path.join(HERE, "ab_analyze.py"), T] + [f"{n}:{k}:{p}" for n, k, p in runs] + ["--json", js]
    if A.board == "k1":
        cmd.append("--skip-zero-cost")
    print(f"== {c}")
    print(subprocess.run(cmd, capture_output=True, text=True).stdout.rstrip())
    rows = json.load(open(js))
    # outputs
    same = []
    if A.board == "k1":
        ref = None
        for n, _, _ in runs:
            outs, ver = k1_outputs(os.path.join(O, n + ".log"))
            if ref is None:
                ref = (n, outs, ver)
            same.append(f"{n}: outputs {'=' if outs == ref[1] else 'DIFFER'} verify {ver}")
    else:
        names = [n for n, _, _ in runs]
        dumps = sorted({os.path.basename(f).split(".", 1)[1] for f in glob.glob(os.path.join(O, names[0] + ".*.out"))})
        for n in names[1:]:
            bad = [d for d in dumps if not os.path.exists(os.path.join(O, f"{n}.{d}")) or
                   not filecmp.cmp(os.path.join(O, f"{names[0]}.{d}"), os.path.join(O, f"{n}.{d}"), False)]
            same.append(f"{n}: {len(dumps) - len(bad)}/{len(dumps)} dumps byte-identical to {names[0]}" + (f" DIFF {bad}" if bad else ""))
    print("  " + "\n  ".join(same))
    st = {}
    for arm in ("legacy", "canon"):
        rs = [r for r in rows if r["label"].startswith(arm)]
        ms = [r["makespan_ms"] for r in rs if r["makespan_ms"] is not None]
        st[arm] = dict(n=len(rs), makespan_ms=[round(x, 3) for x in ms], misses=[r["misses"] for r in rs],
                       order_violations=sum(r["order_violations"] for r in rs), early=sum(r["early_releases"] for r in rs),
                       missing=sum(r["missing"] for r in rs), order_same=all(r["order_same_as_first"] for r in rs))
        print(f"  {arm:7s} n={len(rs)} makespan_ms={st[arm]['makespan_ms']} misses={st[arm]['misses']} "
              f"order_violations={st[arm]['order_violations']} early={st[arm]['early']} missing={st[arm]['missing']}")
    report[c] = dict(stats=st, outputs=same)
json.dump(report, open(os.path.join(A.out, "ab_summary.json"), "w"), indent=1)
