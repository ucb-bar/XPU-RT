#!/usr/bin/env python3
"""vq-rt-gantt in-walker profiles (back to back, 12 epochs, 2 warm):
  prof_npu.txt  every NPU model on hart 16 as a chain of its op-range groups (vq-concurrent's groups for DA-V2 252 / 154,
                CLIPSeg 160 / 352, ViPlanner; whole jobs for the student, the support net and the 5 parser graphs); each
                group its own htp range with the host sync, as the solver's group cost model assumes
  prof_cpu.txt  map on an A55 (CPU 4), VAD on an A55 (CPU 5), ASR on the A78C x4 team: independent chains
Writes tabs/prof_*.txt and tabs/groups_rt.json (the groups the solver and the tables use)."""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import xw_table as xt  # noqa: E402
from common import W, UNITS, NPU, B4  # noqa: E402

GC = json.load(open("/scratch2/dima/vq_concurrent/tabs/groups.json"))
g = lambda k: GC[k]["groups"] if isinstance(GC[k], dict) else GC[k]
GR = {"da2": g("da2_252"), "da2s": g("da2_154"), "clips": g("clip160"), "vipl": g("vipl")}
for n in ("stu", "sup", "q0", "qh"):
    GR[n] = [[0, UNITS[n]]]
for n in GR:
    assert GR[n][-1][1] == UNITS[n], (n, GR[n][-1], UNITS[n])
json.dump({f"{n}@H": {"groups": v} for n, v in GR.items()}, open(f"{W}/tabs/groups_rt.json", "w"), indent=1)

ents, nodes, t = [], [], 0.0
order = ["stu", "da2", "da2s", "clips", "vipl", "sup", "q0", "qh"]
for ni, n in enumerate(order):
    nodes.append((n, f"{n}@H", 0.0, 0.0))
    for gi, (u0, u1) in enumerate(GR[n]):
        i = len(ents)
        pr = [(i - 1, 0)] if i else []
        ents.append(xt.Entry(id=i, node=n, inst=0, group=gi, job=ni, u0=u0, u1=u1, start=t, dur=1.0, rem=1.0, rel=0.0, dl=1e4,
                             root=(i == 0), cpus=NPU, preds=pr))
        t += 1.0
ents[0].preds = [(len(ents) - 1, 1)]
xt.write_table(f"{W}/tabs/prof_npu.txt", 0.0, 12, 2, 0.0, nodes, len(order), ents, comment="vq-rt-gantt NPU group profile chain")

ents, nodes = [], []
for ni, (n, m, cpus) in enumerate((("map", "map", [4]), ("vad", "vad", [5]), ("asr", "asr", B4))):
    nodes.append((n, m, 0.0, 0.0))
    ents.append(xt.Entry(id=ni, node=n, inst=0, group=0, job=ni, u0=0, u1=1, start=0.0, dur=1.0, rem=1.0, rel=0.0, dl=1e4,
                         root=True, cpus=cpus, preds=[(ni, 1)]))
xt.write_table(f"{W}/tabs/prof_cpu.txt", 0.0, 12, 2, 0.0, nodes, 3, ents, comment="vq-rt-gantt CPU profile chains: map A55#4, vad A55#5, asr A78C x4")
print("ok", {n: len(v) for n, v in GR.items()})
