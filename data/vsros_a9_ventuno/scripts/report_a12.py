#!/usr/bin/env python3
"""A12 paired-session tables for REPORT.md (markdown on stdout)."""
import csv, json, math, os
A = "/scratch2/dima/vsros_sweep/a9_ventuno"


def rows(p):
    return list(csv.DictReader(open(p))) if os.path.exists(p) else []


def f(x, n=3):
    try:
        return f"{float(x):.{n}f}"
    except (TypeError, ValueError):
        return "-"


C = rows(f"{A}/results/cells_a12_paired.csv")
OLDD = {r["family"]: r for r in rows(f"{A}/results/cells_cpsat_default_ros.csv")}
OLDT = {r["family"]: r for r in rows(f"{A}/results/cells_cpsat_tuned_ros.csv")}
acc = rows(f"{A}/results/a17_accuracy_table.csv")
print("### A12 paired session: ratios median A(numerator) / median A(denominator), 5 runs per arm, arm order rotated per round\n")
print("| cell | default ROS 2 / A9 XPU-RT | tuned ROS 2 / A9 XPU-RT | A7 vendor ROS 2 / A10 XPU-RT+QNN (scheduling only) | A7 / A9 (whole stacks) | A10 / A9 | A9 unpaired (superseded): default / tuned |")
print("|---|---|---|---|---|---|---|")
for r in C:
    fam = r["family"]
    cell = lambda k: f"{f(r.get('ratio_' + k))} {r.get('ci_' + k, '')}" if r.get("ratio_" + k) else "-"
    print(f"| {fam} | {cell('rd_x9')} | {cell('rt_x9')} | {cell('r7_x10')} | {cell('r7_x9')} | {cell('x10_x9')} | "
          f"{f(OLDD.get(fam, {}).get('ratio'))} / {f(OLDT.get(fam, {}).get('ratio'))} |")
for k, lab in (("rd_x9", "default/A9"), ("rt_x9", "tuned/A9"), ("r7_x10", "A7/A10"), ("r7_x9", "A7/A9"), ("x10_x9", "A10/A9")):
    v = [float(r[f"ratio_{k}"]) for r in C if r.get(f"ratio_{k}") and r["family"] != "legged_nav"]
    if v:
        print(f"\ngeomean {lab} over {len(v)} cells: {math.exp(sum(map(math.log, v)) / len(v)):.3f}", end="")
print("\n\n### Median A (ms) and periodic misses (5-run totals; periodic instances in brackets)\n")
print("| cell | A9 XPU-RT | A10 XPU-RT+QNN | default ROS 2 | tuned ROS 2 | A7 vendor ROS 2 |")
print("|---|---|---|---|---|---|")
for r in C:
    c = lambda a: f"{f(r.get('A_' + a + '_ms'), 2)} ms, {r.get('miss_' + a, '-')} ({r.get('periodic_' + a, '-')})" if r.get('A_' + a + '_ms') else "-"
    print(f"| {r['family']} | {c('x9')} | {c('x10')} | {c('rd')} | {c('rt')} | {c('r7')} |")
print("\n### int8 / build accuracy per arm (A17 bars), next to the ratios\n")
print("| network | our build (A9 XPU-RT, default / tuned ROS 2) | vendor build (A7, A10) |")
print("|---|---|---|")
sel = {r["network"]: r["a17_selected"] for r in rows(f"{A}/results/a17_vendor_selection.csv")}
for n in sorted({a["network"] for a in acc}):
    o = [a for a in acc if a["network"] == n and a["build"].startswith("ours")]
    v = [a for a in acc if a["network"] == n and a["build"] == sel.get(n)]
    ot = f"{o[0]['build']}: {o[0]['value']} ({'pass' if o[0]['passes'] == 'True' else 'FAIL'}, bar {o[0]['bar']})" if o else "-"
    vt = f"{v[0]['build']}: {v[0]['value']} ({'pass' if v[0]['passes'] == 'True' else 'FAIL'})" if v else sel.get(n, "-")
    print(f"| {n} | {ot} | {vt} |")
