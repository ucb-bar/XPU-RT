"""results.csv -> ../common/results.csv: only the workload-arms every solver returned a schedule for."""
import csv, collections, os
H = os.path.dirname(os.path.abspath(__file__))
rows = list(csv.DictReader(open(f"{H}/results.csv")))
solvers = {r["solver"] for r in rows}
ok = collections.defaultdict(set)
for r in rows:
    try:
        if float(r["objective"]) > 0: ok[(r["arm"], r["workload"])].add(r["solver"])
    except ValueError:
        pass
keep = {k for k, s in ok.items() if s == solvers}
out = [r for r in rows if (r["arm"], r["workload"]) in keep]
with open(f"{H}/../common/results.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, rows[0].keys()); w.writeheader(); w.writerows(out)
print(f"{len(solvers)} solvers, {len(keep)} common workload-arms of {len(ok)}")
