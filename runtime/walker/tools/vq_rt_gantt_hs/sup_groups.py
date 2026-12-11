#!/usr/bin/env python3
"""vq-rt-gantt-hs: cut the support decoder (supf_s_224x308) into ~1 ms op-range groups at safe cuts, as the contention study
(hard-smoke gen_hard.py sup_groups) did for sups2; inputs = h03's `htp cutmap` and `htp run --prof` (out/h03). Group
durations here are the htp-run estimates; the tables use the in-walker group medians of h04. Updates W/tabs/groups.json
(sup) and writes W/tabs/prof_sup.txt (a 12-epoch chain of the sup groups for the in-walker profile)."""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import xw_table as xt  # noqa: E402
from common import W, UNITS, NPU  # noqa: E402

X = f"{W}/xfer/h03/out/h03"
ms = [float(l.split()[5]) for l in open(f"{X}/prof_supf.txt") if l.startswith("PROFOP")]
cm = {int(l.split()[1]): int(l.split()[3]) for l in open(f"{X}/cut_supf.txt") if l.startswith("CUT")}
allowed = [i for i in range(1, len(ms)) if cm.get(i, 1) == 0]
pre = [0.0]
for x in ms:
    pre.append(pre[-1] + x)
T = pre[-1]
G = max(1, round(T / 1.0))
cuts, last = [], 0
for k in range(1, G):
    cand = [i for i in allowed if i > last]
    b = min(cand, key=lambda i: abs(pre[i] - T * k / G))
    if b in cuts:
        continue
    cuts.append(b); last = b
b = [0] + cuts + [len(ms)]
grp = [[0 if g == 0 else 1 + b[g], 1 + b[g + 1]] for g in range(len(b) - 1)]
assert grp[-1][1] == UNITS["sup"], (grp[-1], UNITS["sup"])
est = [round(pre[b[g + 1]] - pre[b[g]], 4) for g in range(len(b) - 1)]
GR = json.load(open(f"{W}/tabs/groups.json"))
GR["sup"] = grp
json.dump(GR, open(f"{W}/tabs/groups.json", "w"), indent=1)
ents = []
for gi, (u0, u1) in enumerate(grp):
    ents.append(xt.Entry(id=gi, node="sup", inst=0, group=gi, job=0, u0=u0, u1=u1, start=float(gi), dur=1.0, rem=1.0, rel=0.0,
                         dl=1e4, root=(gi == 0), cpus=NPU, preds=[(gi - 1, 0)] if gi else [(len(grp) - 1, 1)]))
xt.write_table(f"{W}/tabs/prof_sup.txt", 0.0, 12, 2, 0.0, [("sup", "sup@H", 0.0, 0.0)], 1, ents,
               comment="vq-rt-gantt-hs supf group profile chain")
print(len(grp), grp, est, round(T, 3))
