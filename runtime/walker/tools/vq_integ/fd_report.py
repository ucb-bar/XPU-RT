#!/usr/bin/env python3
"""vq-integ: forest_dog re-solve runs in forest_dog's metrics.py table format (policy median / max, misses > 20 ms; ViPlanner
median, misses > 100 ms; YOLO misses > 10 ms; per-node medians) + makespan of the perception DAG per frame (last
ViPlanner group end - frame release), NPU busy (HTPBUSY) and board power (POWER) from the logs.
  fd_report.py PREFIX ARM:TABLE ... (traces out/<PREFIX>/<PREFIX>_<ARM>_r<k>.0.csv, logs .log)"""
import os
STUDY_ROOT = os.environ.get("XPURT_STUDY_ROOT", os.path.expanduser("~/xpurt_studies"))  # study work folders, outside the repo
import collections
import glob
import json
import re
import statistics as st
import sys
sys.path.insert(0, f"{STUDY_ROOT}/forest_dog_vq_dlm")
import metrics  # noqa: E402

W = f"{STUDY_ROOT}/vq_integ"
P = sys.argv[1]
out = {}
for spec in sys.argv[2:]:
    arm, table = spec.split(":")
    H, warm, rel, last = metrics.read_table(table)
    rows = []
    for tr in sorted(glob.glob(f"{W}/out/{P}/{P}_{arm}_r*.0.csv")):
        m = metrics.run(table, tr)
        names = rel["_nodes"]
        ends = collections.defaultdict(float)
        t0 = None
        for ln in open(tr):
            if ln.startswith("entry"):
                continue
            e, ep, node, inst, grp, job, s, t, cpu, stt, t0 = ln.strip().split(",")
            if node in ("viplanner", "da2", "clipseg", "yolo") and int(ep) >= warm:
                f = int(ep) * round(H / 100) + int(inst) if H > 100 else int(ep)
                ends[f] = max(ends[f], (int(t) - int(t0)) / 1e6 - (int(ep) * H + (int(inst) * 100.0 if H > 100 else 0.0)))
        ms = sorted(ends.values())
        log = open(tr.replace(".0.csv", ".log")).read()
        pw = re.search(r"POWER idle_W=([\d.]+) window_W=([\d.]+)", log)
        hb = re.search(r"HTPBUSY.*?frac=([\d.]+)", log) or re.search(r"HTPBUSY[^\n]*busy=([\d.]+)", log)
        m["_makespan"] = {"median": round(st.median(ms), 2), "p99": round(ms[int(.99 * (len(ms) - 1))], 2), "max": round(ms[-1], 2), "n": len(ms)}
        m["_power"] = {"idle_W": float(pw.group(1)), "window_W": float(pw.group(2))} if pw else None
        m["_htpbusy"] = re.search(r"HTPBUSY[^\n]*", log).group(0) if "HTPBUSY" in log else None
        rows.append((tr.rsplit("/", 1)[1], m))
    out[arm] = rows
json.dump(out, open(f"{W}/results/{P}_runs.json", "w"), indent=1)
print("| arm | run | policy median / max ms | policy misses > 20 | ViPlanner median ms | ViPlanner misses > 100 | YOLO median ms | YOLO misses > 10 | perception makespan median / p99 / max ms | SmolVLA response median / max ms | board W (idle) |")
print("|---|---|---|---|---|---|---|---|---|---|---|")
for arm, rows in out.items():
    for name, m in rows:
        lo, vp, yo, sv = m.get("loco", {}), m.get("viplanner", {}), m.get("yolo", {}), m.get("svla")
        pw = m["_power"]
        print(f"| {arm} | {name.split('_r')[-1].split('.')[0]} | {lo.get('median')} / {lo.get('max')} | {lo.get('miss')} / {lo.get('n')} | {vp.get('median')} | {vp.get('miss')} / {vp.get('n')} | "
              f"{yo.get('median')} | {yo.get('miss')} / {yo.get('n')} | {m['_makespan']['median']} / {m['_makespan']['p99']} / {m['_makespan']['max']} | "
              f"{(str(sv['median']) + ' / ' + str(sv['max'])) if sv else '-'} | {pw['window_W'] if pw else '-'} ({pw['idle_W'] if pw else '-'}) |")
