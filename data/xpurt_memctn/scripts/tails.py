#!/usr/bin/env python3
"""Residual quantiles of measured / predicted dispatch duration on the walker board runs (per model and kind),
with the final MCM parameters: the tail allowance the solver ranking adds (work/mcm_params.json "tail")."""
import collections, json, sys
import numpy as np
sys.path.insert(0, "/scratch2/dima/xpurt_memctn/scripts")
import fit as F
import memctn
import os; p = json.load(open(os.environ.get("MCM", F.W + "/mcm_params.json"))); M = memctn.MemModel(p)
F.USE_RW = "bytes_w" in p
rows = F.prep(F.load_sets("walker"))
q = collections.defaultdict(list)
for r in rows:
    q[(r["m"], r["k"])].append(r["r"] / F.pred_ratio(M, r))
out = {}
for (m, k), v in sorted(q.items()):
    v = np.array(v)
    out.setdefault(m, {})[k] = {f"p{x}": round(float(np.percentile(v, x)), 4) for x in (50, 90, 95, 99)}
    print(m, k, len(v), out[m][k])
json.dump(out, open(os.environ.get("TAILS", F.W + "/tails.json"), "w"), indent=1)
