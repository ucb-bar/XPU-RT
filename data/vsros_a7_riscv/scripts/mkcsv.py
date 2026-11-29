#!/usr/bin/env python3
"""cells_cpsat_existing_rt.csv for a board from the per-cell summary.json files (analyze.py output).
  mkcsv.py <platform> <results dir> <out.csv> <cell>:<family>:<config>:<solve_status>:<note> ...
Misses / periodic counts are summed over the 5 runs of each arm (as cells_cpsat_default_ros.csv)."""
import csv, json, os, sys
plat, rd, out = sys.argv[1:4]
cols = "platform,family,config,solve_status,ratio,ci_lo,ci_hi,a_ros_med,a_xpurt_med,n_ros,n_xpurt,note,xpurt_miss,xpurt_periodic,ros_miss,ros_periodic".split(",")
rows = []
for spec in sys.argv[4:]:
    cell, fam, cfg, st, note = spec.split(":", 4)
    f = f"{rd}/{cell}/summary.json"
    r = dict(platform=plat, family=fam, config=cfg, solve_status=st, note=note)
    if os.path.exists(f):
        s = json.load(open(f))
        xp = s.get("xpcp") or s.get("xpurt") or []; ro = s.get("ros", [])
        ok = lambda L: [x for x in L if "A" in x]
        ratio = s.get("ratio_cpsat", s.get("ratio")); ci = s.get("ci_cpsat", s.get("ci"))
        r.update(ratio=f"{ratio:.4f}" if ratio else "", ci_lo=f"{ci[0]:.4f}" if ci else "", ci_hi=f"{ci[1]:.4f}" if ci else "",
                 a_ros_med=f"{s['a_ros_med']:.3f}" if s.get("a_ros_med") else "",
                 a_xpurt_med=f"{s.get('a_xpcp_med', s.get('a_xpurt_med')):.3f}" if s.get("a_xpcp_med", s.get("a_xpurt_med")) else "",
                 n_ros=len(ok(ro)), n_xpurt=len(ok(xp)),
                 xpurt_miss=sum(x["miss"] for x in ok(xp)), xpurt_periodic=sum(x["declared"] for x in ok(xp)),
                 ros_miss=sum(x["miss"] for x in ok(ro)), ros_periodic=sum(x["declared"] for x in ok(ro)))
        undeliv = sum(x["declared"] - x["delivered"] for x in ok(ro))
        if undeliv: r["note"] += f"; ROS undelivered periodic instances {undeliv}"
    else:
        r["note"] += "; pending"
    rows.append(r)
with open(out, "w") as f:
    w = csv.DictWriter(f, fieldnames=cols); w.writeheader(); w.writerows(rows)
print(open(out).read())
