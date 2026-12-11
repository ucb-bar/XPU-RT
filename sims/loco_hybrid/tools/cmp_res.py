"""cmp_res.py A.json B.json [C.json ...]: per env (cell / level) success, fell, x, t side by side, and a summary line per
file (successes, falls, mean x, mean hook latency, board plan_ms median when present)."""
import json, sys
import numpy as np
R = [json.load(open(f))["results"] for f in sys.argv[1:]]
names = [f.split("/")[-1].replace(".json", "") for f in sys.argv[1:]]
print("env cell".ljust(26) + " | ".join(n[:30].ljust(30) for n in names))
for i in range(len(R[0])):
    c = R[0][i].get("cell") or ("L%s" % R[0][i].get("level"))
    print(str(c).ljust(26) + " | ".join(f"{'OK ' if r[i]['success'] else ('F  ' if r[i]['fell'] else '-  ')}x {r[i]['x']:5.2f} t {r[i]['t']:5.1f}".ljust(30) for r in R))
for n, r in zip(names, R):
    bp = [p[1] for e in r for p in e.get("board_plans", [])]
    print(f"{n}: success {sum(e['success'] for e in r)}/{len(r)} falls {sum(e['fell'] for e in r)} mean x {np.mean([e['x'] for e in r]):.2f}"
          f" hook lat {np.mean([e.get('mean_hook_latency_ms', 0) for e in r]):.1f} ms" + (f" board plan_ms med {np.median(bp):.1f} p99 {np.percentile(bp, 99):.1f} (n {len(bp)})" if bp else ""))
