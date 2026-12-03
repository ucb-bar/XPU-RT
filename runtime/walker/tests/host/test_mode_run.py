#!/usr/bin/env python3
"""Host test of the mode run (vq-integ): three synthetic mode tables with different hyper periods (40 / 20 / 80 ms) run
as one sequence of epochs with a scripted mode sequence. Checks: every epoch latched the scripted mode, base(g) =
base(g-1) + H(mode(g-1)), every entry of every epoch ran (status 0) once in the table of its epoch's mode, no entry
started before its gate, every same-epoch pred and every cross-epoch pred whose epoch ran the same mode finished before
the dependant started, team results exact (SYNTH bad_items 0).
  python3 tests/host/test_mode_run.py BUILD/xw_interp_host MB_INTERP_DIR WORKDIR"""
import os
import re
import subprocess
import sys

BIN, MBI, W = sys.argv[1], sys.argv[2], sys.argv[3]
sys.path.insert(0, MBI)
sys.path.insert(0, os.path.join(MBI, "tests_mm"))
import mm_tools as mt  # noqa: E402
from test_walker_host import synth_table  # noqa: E402

os.makedirs(W, exist_ok=True)
fails = []
Hs = [40.0, 20.0, 80.0]
tabs = []
for i, H in enumerate(Hs):
    p = f"{W}/mode{i}.txt"
    synth_table(p, H, 1, 0, 100 + i)
    tabs.append(p)
seq = [0] * 5 + [1] * 10 + [2] * 4 + [0] * 3 + [1] * 2 + [2] * 6
E = len(seq)
mf = f"{W}/models.txt"
open(mf, "w").write("model sa synth 0 0 8 4000\nmodel sb synth 0 0 6 20000\nmodel sc synth 0 0 4 100000\n")
spec = ",".join(f"{m}:1" for m in seq)
cmd = [BIN, "mm", "--models", mf, "--tables", ",".join(tabs), "--out", f"{W}/out", "--mode-epochs", str(E),
       "--mode-warm", "1", "--mode-seq", spec]
p = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
if p.returncode:
    print(p.stdout[-2000:], p.stderr[-2000:])
    fails.append(f"rc {p.returncode}")
eps = {}
for l in p.stdout.splitlines():
    m = re.match(r"MODEEP (\d+) mode=(-?\d+) base_ns=(\d+) latch_ns=(\d+)", l)
    if m:
        eps[int(m[1])] = (int(m[2]), int(m[3]), int(m[4]))
if [eps.get(g, (-9,))[0] for g in range(E)] != seq:
    fails.append("latched modes")
for g in range(1, E):
    if eps[g][1] - eps[g - 1][1] != int(Hs[seq[g - 1]] * 1e6):
        fails.append(f"base {g}")
        break
late_latch = sum(1 for g in range(E) if eps[g][2] < eps[g][1] - 2_000_000 - 1000)
if late_latch:
    fails.append(f"{late_latch} epochs latched earlier than base - 2 ms")
if "bad_items=0" not in p.stdout or re.search(r"bad_items=[1-9]", p.stdout):
    fails.append("synth results")
nrec = 0
for t, path in enumerate(tabs):
    T = mt.read_table(path)
    rows = mt.trace_rows(f"{W}/out.{t}.csv")
    nrec += len(rows)
    got = {(int(r["entry"]), int(r["epoch"])): (int(r["start_ns"]), int(r["end_ns"]), int(r["status"])) for r in rows}
    mine = [g for g in range(E) if seq[g] == t]
    for e in T["ents"]:
        for g in mine:
            if (e["id"], g) not in got or got[(e["id"], g)][2] != 0:
                fails.append(f"t{t} e{e['id']} g{g} missing")
                continue
            s = got[(e["id"], g)][0]
            if e["root"] and s < eps[g][1] + int(e["start"] * 1e6) - 1000:
                fails.append(f"t{t} e{e['id']} g{g} early")
            for pr, eoff in e["preds"]:
                pg = g - eoff
                if pg < 0 or seq[pg] != t:
                    continue
                if got[(pr, pg)][1] > s:
                    fails.append(f"t{t} e{e['id']} g{g} pred {pr}@{pg}")
    if any(g not in mine for (_, g) in got):
        fails.append(f"t{t} ran epochs of other modes")
print(f"mode run: epochs={E} switches={sum(1 for g in range(1, E) if seq[g] != seq[g-1])} records={nrec}")
print("FAILS:", ", ".join(fails[:10]) if fails else "none")
