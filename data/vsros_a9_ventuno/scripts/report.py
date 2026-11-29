#!/usr/bin/env python3
"""A9 VENTUNO: tables for REPORT.md (selection table, per-cell new/old ratios, misses, NPU-lane use) -> stdout (markdown)."""
import csv, json, os
A = "/scratch2/dima/vsros_sweep/a9_ventuno"


def rows(p):
    return list(csv.DictReader(open(p))) if os.path.exists(p) else []


def f(x, n=3):
    try:
        return f"{float(x):.{n}f}"
    except (TypeError, ValueError):
        return "-"


sel = rows(f"{A}/results/selection_table.csv")
nets = sorted({r["network"] for r in sel}, key=lambda n: (n.split("_")[0], n))
print("### Selection table (isolated latency, median of 20 after 5 warm-ups; rel-L2 vs fp32 on the 8 held-out A8 inputs)\n")
print("| network | selected | neon best (cfg) ms | htp ms | aocl ms | rel-L2 neon / htp / aocl | MB int8 codegen rel-L2 (A8) | threshold | htp CPU-fallback ops | byte check |")
print("|---|---|---|---|---|---|---|---|---|---|")
for n in nets:
    R = [r for r in sel if r["network"] == n]
    neon = min((r for r in R if r["backend"] == "neon"), key=lambda r: float(r["latency_ms"]))
    htp = next(r for r in R if r["backend"] == "htp")
    aocl = next(r for r in R if r["backend"] == "aocl")
    s = next((r["config"] for r in R if r["selected"] == "True"), "none")
    chk = "; ".join(sorted({r["byte_check"] for r in R if r["byte_check"] and r["config"] in ("b1", "htp")}))
    print(f"| {n} | **{s}** | {f(neon['latency_ms'])} ({neon['config']}) | {f(htp['latency_ms'])} | {f(aocl['latency_ms'])} | "
          f"{f(neon['rel_l2_mean'], 4)} / {f(htp['rel_l2_mean'], 4)} / {f(aocl['rel_l2_mean'], 4)} | {f(neon['mb_int8_rel_l2'], 4)} ({neon['mb_int8_build']}) | "
          f"{f(neon['threshold'], 4)} | {htp['cpu_fallback_ops']} | {chk} |")

D = {r["family"]: r for r in rows(f"{A}/results/cells_cpsat_default_ros.csv")}
T = {r["family"]: r for r in rows(f"{A}/results/cells_cpsat_tuned_ros.csv")}
print("\n### Per cell: ratio = median A(ROS 2) / median A(XPU-RT) (> 1 favours XPU-RT), new (A9) vs old (scalar codegen, CPU only)\n")
print("| cell | solve | default new [95 % CI] | default old | tuned new [95 % CI] | tuned old | A7 vendor (as run) | A(XPU-RT) ms default / tuned session | A(ROS) ms default / tuned |")
print("|---|---|---|---|---|---|---|---|---|")
for fam in D:
    d, t = D[fam], T.get(fam, {})
    print(f"| {fam} | {d.get('solve_status')} | {f(d.get('ratio'))} [{f(d.get('ci_lo'))}, {f(d.get('ci_hi'))}] | {f(d.get('old_ratio'))} | "
          f"{f(t.get('ratio'))} [{f(t.get('ci_lo'))}, {f(t.get('ci_hi'))}] | {f(t.get('old_ratio'))} | {f(d.get('old_a7_ratio'))} | "
          f"{f(d.get('a_xpurt_med'), 2)} / {f(t.get('a_xpurt_med'), 2)} | {f(d.get('a_ros_med'), 2)} / {f(t.get('a_ros_med'), 2)} |")
print("\n### Periodic deadline misses (totals over each arm's 5 runs; periodic instances in brackets)\n")
print("| cell | XPU-RT (default session) | default ROS 2 | XPU-RT (tuned session) | tuned ROS 2 | XPU-RT shed/skipped entries (both sessions) |")
print("|---|---|---|---|---|---|")
for fam in D:
    d, t = D[fam], T.get(fam, {})
    print(f"| {fam} | {d.get('xpurt_miss', '-')} ({d.get('xpurt_periodic', '-')}) | {d.get('ros_miss', '-')} ({d.get('ros_periodic', '-')}) | "
          f"{t.get('xpurt_miss', '-')} ({t.get('xpurt_periodic', '-')}) | {t.get('ros_miss', '-')} ({t.get('ros_periodic', '-')}) | "
          f"{d.get('xpurt_dropped', '-')} / {t.get('xpurt_dropped', '-')} |")
print("\n### Placement\n")
print("| cell | XPU-RT schedule (kind+width: jobs) | tuned ROS 2 (A6 on the selected backends) |")
print("|---|---|---|")
for fam in D:
    print(f"| {fam} | {D[fam].get('xpurt_placement', '')} | {T.get(fam, {}).get('ros_placement', '')} |")
