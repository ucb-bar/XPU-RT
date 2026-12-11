"""Solver Pareto sweep (K3 port, reused for the VENTUNO Q): out/*.json (runner.py) -> results.csv in the reference schema."""
import csv, glob, json, os
HERE = os.path.dirname(os.path.abspath(__file__))
COLS = ["arm", "family", "pair", "workload", "ops", "periodic_ops", "combos", "solver", "objective", "all_ops",
        "misses", "wall_s", "cpsat_status", "cpsat_gap", "prec_viol", "overlap_viol", "inf_dur_assign", "error"]
rows = []
for f in sorted(glob.glob(os.path.join(HERE, "..", "out", "*.json"))):
    d = json.load(open(f))
    fam, pair = d["workload"][len("networks_"):].rsplit("_", 1)
    cs = d.get("cpsat") or {}
    rows.append(dict(arm=d["arm"], family=fam, pair=pair, workload=d["workload"], ops=d.get("ops"),
                     periodic_ops=d.get("periodic_ops"), combos=d.get("combos"), solver=d["solver"],
                     objective=d.get("objective", ""), all_ops=d.get("all_ops", ""), misses=d.get("misses", ""),
                     wall_s=d.get("wall_s", ""), cpsat_status=cs.get("status", ""), cpsat_gap=cs.get("gap", ""),
                     prec_viol="", overlap_viol="", inf_dur_assign="", error=d.get("error", "")))
with open(os.path.join(HERE, "results.csv"), "w", newline="") as fh:
    w = csv.DictWriter(fh, COLS); w.writeheader(); w.writerows(rows)
print(len(rows), "rows")
