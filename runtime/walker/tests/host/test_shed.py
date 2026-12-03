#!/usr/bin/env python3
"""Host test of priority shedding (Q566; DESIGN.md "Shedding") on the walker core with the synth executor.

One walker (hart 0, flat platform), hyperperiod 40 ms, spin models (exact wall time): a protected student `stu` (class
0 via --shed-class; 10 ms period and deadline, 0.2 ms), a navigation chain `nav` (20 ms period, 8 groups of 2 ms) and
a support net `sup` (40 ms, 8 groups of 2 ms). Perception is planned at 1/1.6 of its real cost, so the plan fits (U
0.77) and the run is overloaded (real U 1.22): lateness cascades without shedding.
Checks:
  - shed classes: --shed-class stu:0 gives stu 0, nav 1, sup 2 (rate-monotonic among the rest); without it, every node
    is ranked rate-monotonically (stu 1, nav 2, sup 3);
  - --shed 1: the student is never shed and never misses its deadline; a larger share of support jobs is shed than of
    navigation jobs, navigation completes at least 40 % of its jobs and every completed one on time (the 1.6x cost
    error is in every group, so the protection bound, computed from the plan, cannot save all of them); the SHED lines
    match the trace;
  - --shed 0: the overload cascades (student deadline misses);
  - an infeasible plan (a navigation gate past the hyperperiod, after the student in the list): the navigation job is
    shed when the walker reaches it, not at its gate, and the student neither misses nor is shed.
  python3 tests/host/test_shed.py BUILD/xwsynth_host WORKDIR"""
import csv
import os
import re
import subprocess
import sys

BIN, W = sys.argv[1], sys.argv[2]
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "tools"))
import xw_table as xt  # noqa: E402

os.makedirs(W, exist_ok=True)
fails = []
# spin models (wall time, exact on a loaded host): real ms per group = US / 1000 x units; planned = real / 1.6
US = {"stu": 200, "nav": 2000, "sup": 2000}
NG = {"stu": 1, "nav": 8, "sup": 8}
open(f"{W}/models.txt", "w").write("".join(f"model {n} spin 0 0 {NG[n]} {US[n]}\n" for n in US))


def run(table, *flags):
    p = subprocess.run([BIN, f"{W}/models.txt", table, f"{W}/out", "--platform", "flat", *flags], capture_output=True,
                       text=True, timeout=300)
    if p.returncode:
        fails.append(f"rc {p.returncode} {flags}: {p.stderr[-300:]}")
    return p.stdout, list(csv.DictReader(open(f"{W}/out.0.csv")))


# the table: one walker, list order = planned start; the student planned at its release, perception back to back
H, PLAN = 40.0, 1.6
nodes = [("stu", "stu", 10.0, 10.0), ("nav", "nav", 20.0, 20.0), ("sup", "sup", 40.0, 40.0)]
ents, njobs, free = [], 0, 0.0
jobs = sorted([(k * P, n, k, P, D) for n, _, P, D in nodes for k in range(int(round(H / P)))],
              key=lambda j: (j[0], ["stu", "nav", "sup"].index(j[1])))
last = {}
for rel, n, k, P, D in jobs:
    d = US[n] / 1000.0 / (PLAN if n != "stu" else 1.0)
    t = max(rel, free) if n != "stu" else rel
    first = len(ents)
    for g in range(NG[n]):
        ents.append(xt.Entry(id=len(ents), node=n, inst=k, group=g, job=njobs, u0=g, u1=g + 1,
                             start=t, dur=d, rem=d * (NG[n] - g), rel=rel, dl=rel + D, root=(g == 0), cpus=[0],
                             preds=[(len(ents) - 1, 0)] if g else []))
        t += d
    if n != "stu":
        free = t
    last[(n, k)] = len(ents) - 1
    ents[first].preds = [(last[(n, k - 1)], 0)] if k else []
    njobs += 1
for n, _, P, _ in nodes:                      # instance order across hyperperiods
    k0 = [e for e in ents if e.node == n and e.inst == 0 and e.group == 0][0]
    k0.preds.append((last[(n, int(round(H / P)) - 1)], 1))
xt.write_table(f"{W}/shed.txt", H, 40, 4, 0.0, nodes, njobs, ents, comment="test_shed: perception planned at 1/1.6 of its real cost")
planned = sum(e.dur for e in ents) / H
real = sum(US[e.node] / 1000.0 for e in ents) / H
T = xt.read_table(f"{W}/shed.txt")


def per_node(rows):
    """per node: jobs, shed jobs (status 2 at the entry where dropped), misses (completed after the deadline)"""
    byjob = {}
    for r in rows:
        e = T["ents"][int(r["entry"])]
        if int(r["epoch"]) < T["warm"]:
            continue
        byjob.setdefault((int(r["epoch"]), e["job"]), []).append((e, r))
    out = {n["name"]: {"jobs": 0, "shed": 0, "miss": 0} for n in T["nodes"]}
    t0 = int(rows[0]["t0_ns"])
    for (ep, j), L in byjob.items():
        e0 = L[0][0]
        d = out[T["nodes"][e0["node"]]["name"]]
        d["jobs"] += 1
        st = [int(r["status"]) for _, r in L]
        if 2 in st:
            d["shed"] += 1
            continue
        end = max(int(r["end_ns"]) for _, r in L)
        d["miss"] += end > t0 + int((ep * H + e0["dl"]) * 1e6) + 200_000      # 0.2 ms tolerance (host timer noise)
    return out


def classes(stdout):
    return {m[1]: int(m[2]) for m in re.finditer(r"^SHED table=\S+ node=(\S+) class=(-?\d+)", stdout, re.M)}


out0, rows0 = run(f"{W}/shed.txt", "--shed", "0")
n0 = per_node(rows0)
out1, rows1 = run(f"{W}/shed.txt", "--shed", "1", "--shed-class", "stu:0")
n1 = per_node(rows1)
outd, _ = run(f"{W}/shed.txt", "--shed", "1")
if classes(out1) != {"stu": 0, "nav": 1, "sup": 2}:
    fails.append(f"classes with --shed-class {classes(out1)}")
if classes(outd) != {"stu": 1, "nav": 2, "sup": 3}:
    fails.append(f"default rate-monotonic classes {classes(outd)}")
if "SHED " in out0:
    fails.append("SHED lines with --shed 0")
if n1["stu"]["shed"] or n1["stu"]["miss"]:
    fails.append(f"student shed / missed with --shed 1: {n1['stu']}")
frac = {n: n1[n]["shed"] / max(1, n1[n]["jobs"]) for n in ("nav", "sup")}
if not frac["sup"] > frac["nav"]:
    fails.append(f"support not shed before navigation: {n1}")
if frac["nav"] > 0.6 or n1["nav"]["miss"]:
    fails.append(f"navigation mostly shed or late: {n1['nav']}")
if not n0["stu"]["miss"]:
    fails.append(f"no cascade without shedding (overload too small on this host?): {n0}")
prot = 0
for m in re.finditer(r"^SHED table=\S+ node=(\S+) class=-?\d+ shed_jobs=(\d+) shed_protect=(\d+)", out1, re.M):
    k = sum(1 for r in rows1 if T["nodes"][T["ents"][int(r["entry"])]["node"]]["name"] == m[1] and r["status"] == "2")
    prot += int(m[3])
    if k != int(m[2]) or int(m[3]) > k:
        fails.append(f"SHED line {m[1]} vs trace {k}")
if not prot:
    fails.append("no job shed to protect a lower-class entry")
# infeasible plan (as the over-cap hard-smoke R0 20 Hz table): a navigation job gated at 55 ms of a 40 ms hyperperiod,
# after the student's last entry in the list. The shed rules drop it when the walker reaches it, not at its gate, so
# the next epoch's student is not held behind it (it would start 15 ms late, past its 10 ms deadline).
E2 = [xt.Entry(id=k, node="stu", inst=k, group=0, job=k, u0=0, u1=1, start=10.0 * k, dur=0.2, rem=0.2, rel=10.0 * k,
               dl=10.0 * k + 10.0, root=True, cpus=[0], preds=[(k - 1, 0)] if k else [(3, 1)]) for k in range(4)]
E2.append(xt.Entry(id=4, node="nav", inst=0, group=0, job=4, u0=0, u1=1, start=55.0, dur=2.0, rem=2.0, rel=0.0, dl=40.0,
                   root=True, cpus=[0], preds=[(4, 1)]))
xt.write_table(f"{W}/late.txt", 40.0, 20, 2, 0.0, [("stu", "stu", 10.0, 10.0), ("nav", "nav", 40.0, 40.0)], 5, E2,
               comment="test_shed: infeasible plan, a gate past the hyperperiod")
T = xt.read_table(f"{W}/late.txt")
outl, rowsl = run(f"{W}/late.txt", "--shed", "1", "--shed-class", "stu:0")
nl = per_node(rowsl)
if nl["stu"]["shed"] or nl["stu"]["miss"] or nl["nav"]["shed"] != nl["nav"]["jobs"]:
    fails.append(f"infeasible plan: {nl}")
late = [int(r["start_ns"]) - int(r["t0_ns"]) - (int(r["epoch"]) * 40 + 55) * 1000000 for r in rowsl if r["node"] == "nav"]
if any(x >= 0 for x in late):
    fails.append("a shed root entry waited for its gate")
print(f"shed: planned U {planned:.2f}, real U {real:.2f}; infeasible plan: {nl}")
print(f"  --shed 0: {n0}")
print(f"  --shed 1 (stu protected): {n1}")
print("FAILS:", ", ".join(fails[:10]) if fails else "none")
sys.exit(1 if fails else 0)
