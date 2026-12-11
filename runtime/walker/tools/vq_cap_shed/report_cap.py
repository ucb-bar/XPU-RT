#!/usr/bin/env python3
"""xpurt-cap-shed board runs (Q566): planned configuration and utilisation, response / misses per node, shed jobs per
node (trace status 2, with the walker's SHED lines), NPU busy and power. Shed jobs are dropped before the response
metrics and counted separately (a shed job is a lost output, not a late one), as hard-smoke's report.py.
  report_cap.py [PREFIX=r2_] -> $W/results/runs/<run>.json, $W/results/board_table_<PREFIX>.md
(runs PREFIX<cap|over>_<CFG>: cap = the capped plan of CFG (tabs/), over = CFG's over-cap table planned with the cap
off (tabs_nocap/); each run's trace and log are unpacked from $W/xfer/<run>.tar first)"""
import os
STUDY_ROOT = os.environ.get("XPURT_STUDY_ROOT", os.path.expanduser("~/xpurt_studies"))  # study work folders, outside the repo
import csv
import glob
import json
import re
import sys

W = f"{STUDY_ROOT}/xpurt_cap_shed_board"
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "..", "sims", "forest_dog", "walker", "vq_concurrent"))
import analyze_conc as ac  # noqa: E402

PRE = sys.argv[1] if len(sys.argv) > 1 else "r2_"
for tar in sorted(glob.glob(f"{W}/xfer/{PRE}*.tar")):
    os.system(f"tar -C {W} -xf {tar}")
os.makedirs(f"{W}/results/runs", exist_ok=True)
os.makedirs(f"{W}/out/filt", exist_ok=True)
L = ["| run | requested -> planned (U model) | NPU busy board | power W (above idle) | stu p50 / p99 ms, miss | "
     "nav (vipl) p50 / p99 ms, miss | support p50 / p99 ms, miss | shed jobs (protect) per node | classes |",
     "|---|---|---|---|---|---|---|---|---|"]
for csvp in sorted(glob.glob(f"{W}/out/runs/{PRE}*.0.csv")):
    run = os.path.basename(csvp)[:-6]
    kind, cfg = run.split("_", 2)[1], run.split("_", 2)[2]
    tdir = "tabs" if kind == "cap" else "tabs_nocap"
    table = f"{W}/{tdir}/x_{cfg}.table"
    meta = json.load(open(f"{W}/{tdir}/{cfg}.util_cap.json"))
    T = ac.xt.read_table(table)
    rows = list(csv.DictReader(open(csvp)))
    nodes = [n["name"] for n in T["nodes"]]
    bad = {(r["epoch"], T["ents"][int(r["entry"])]["job"]) for r in rows if r["status"] != "0"}
    shedn = {}
    for ep, j in bad:
        if int(ep) >= T["warm"]:
            n = nodes[[e for e in T["ents"] if e["job"] == j][0]["node"]]
            shedn[n] = shedn.get(n, 0) + 1
    with open(f"{W}/out/filt/{run}.0.csv", "w", newline="") as fo:
        w = csv.DictWriter(fo, fieldnames=rows[0].keys())
        w.writeheader()
        for r in rows:
            if (r["epoch"], T["ents"][int(r["entry"])]["job"]) not in bad:
                w.writerow(r)
    log = open(f"{W}/out/runs/{run}.log").read() if os.path.exists(f"{W}/out/runs/{run}.log") else ""
    open(f"{W}/out/filt/{run}.log", "w").write(log)
    shed_lines = {m[1]: {"class": int(m[2]), "shed_jobs_all_epochs": int(m[3]), "shed_protect": int(m[4])}
                  for m in re.finditer(r"^SHED table=\S+ node=(\S+) class=(-?\d+) shed_jobs=(\d+) shed_protect=(\d+)", log, re.M)}
    R = ac.analyze(run, table, outdir=f"{W}/out/filt", save=False)
    R["shed_jobs"] = shedn
    R["shed_lines"] = shed_lines
    R["util_cap"] = meta
    R["result_line"] = next((l for l in log.splitlines() if l.startswith("RESULT mm")), "")
    for n, k in shedn.items():
        R["nodes"].setdefault(n, {})["incomplete"] = k
    json.dump(R, open(f"{W}/results/runs/{run}.json", "w"), indent=1)
    p = R["nodes"]

    def f(n):
        if n not in p:
            return "-"
        if "n" not in p[n]:
            return f"all {p[n].get('incomplete', 0)} shed"
        d = p[n]
        return f"{d['resp_p50']:.1f} / {d['resp_p99']:.1f}, {d['miss']}/{d['n']}" + (f" (+{d['incomplete']} shed)" if d.get("incomplete") else "")
    sh = ", ".join(f"{n} {shedn.get(n, 0)} ({shed_lines.get(n, {}).get('shed_protect', 0)})" for n in nodes if shedn.get(n) or shed_lines.get(n, {}).get("shed_protect"))
    cl = " ".join(f"{n}:{v['class']}" for n, v in shed_lines.items())
    U = meta.get("U_npu", meta["tried"][-1]["U_npu"])
    L.append(f"| {run} | {meta['requested']} -> {meta['plan']} ({U:.3f}) | {R.get('npu_dsp_frac', float('nan')):.3f} | "
             f"{R.get('power_W', float('nan')):.2f} ({R.get('power_above_idle_W', float('nan')):.2f}) | {f('stu')} | {f('vipl')} | "
             f"{f('sup')} | {sh or 'none'} | {cl} |")
open(f"{W}/results/board_table_{PRE.rstrip('_')}.md", "w").write("\n".join(L) + "\n")
print("\n".join(L))
