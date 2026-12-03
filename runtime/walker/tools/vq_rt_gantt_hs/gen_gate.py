#!/usr/bin/env python3
"""vq-rt-gantt-hs gate + in-walker profile table: every NPU model of the high-rate workload as a chain of its op-range groups
on hart 16 (vq-concurrent's groups for DA-V2 252 / 154, CLIPSeg 352 / 160, ViPlanner; whole jobs for the student, the
support net and the parser graphs), back to back, 12 epochs after 2 warm; with --dump the walker writes each model's last
output for the byte-identity gate. Also writes the models files (hs.models; hs_nod2s.models without DA-V2 154 in case the
NPU address-space cap of one walker process, vq-rt-gantt C766a, refuses the full set).
  gen_gate.py -> W/tabs/{gate.txt, gate_nod2s.txt, hs.models, hs_nod2s.models, groups.json}"""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import xw_table as xt  # noqa: E402
from common import W, UNITS, NPU, models  # noqa: E402

GC = json.load(open("/scratch2/dima/vq_concurrent/tabs/groups.json"))
g = lambda k: GC[k]["groups"] if isinstance(GC[k], dict) else GC[k]
GR = {"da2": g("da2_252"), "da2s": g("da2_154"), "clip": g("clip352"), "clips": g("clip160"), "vipl": g("vipl")}
for n in ("stu", "sup", "q0", "qh"):
    GR[n] = [[0, UNITS[n]]]
if os.path.exists(f"{W}/tabs/groups.json"):    # keep the support net's op-range groups of sup_groups.py (h03 cut map)
    GR["sup"] = json.load(open(f"{W}/tabs/groups.json"))["sup"]
for n in GR:
    assert GR[n][-1][1] == UNITS[n], (n, GR[n][-1], UNITS[n])
os.makedirs(f"{W}/tabs", exist_ok=True)
json.dump({n: v for n, v in GR.items()}, open(f"{W}/tabs/groups.json", "w"), indent=1)
open(f"{W}/tabs/hs.models", "w").write(models(True))
open(f"{W}/tabs/hs_nod2s.models", "w").write(models(False))


def chain(path, order):
    ents, nodes, t = [], [], 0.0
    for ni, n in enumerate(order):
        nodes.append((n, f"{n}@H", 0.0, 0.0))
        for gi, (u0, u1) in enumerate(GR[n]):
            i = len(ents)
            ents.append(xt.Entry(id=i, node=n, inst=0, group=gi, job=ni, u0=u0, u1=u1, start=t, dur=1.0, rem=1.0, rel=0.0,
                                 dl=1e4, root=(i == 0), cpus=NPU, preds=[(i - 1, 0)] if i else []))
            t += 1.0
    ents[0].preds = [(len(ents) - 1, 1)]
    xt.write_table(path, 0.0, 12, 2, 0.0, nodes, len(order), ents, comment="vq-rt-gantt-hs gate + group profile chain: " + " ".join(order))


chain(f"{W}/tabs/gate.txt", ["stu", "da2", "da2s", "sup", "clip", "clips", "vipl", "q0", "qh"])
chain(f"{W}/tabs/gate_nod2s.txt", ["stu", "da2", "sup", "clip", "clips", "vipl", "q0", "qh"])
print("ok", {n: len(v) for n, v in GR.items()})
