#!/usr/bin/env python3
"""vq-integ item 3: the warm primitive ahead of a predicted job. Single-hart tables, each a job released periodically
after device idle, with / without warm entries (model `warm`: GPU spin kernel, NPU early-wakeup packet, CPU team spin):
  pg0 / pg1 / pg2: gmpc m1 on the GPU every 100 ms: none / warm 0.5 ms spin 3 ms ahead / keep-warm at 30 + 80 ms
  pn0 / pn2:       SmolVLA chunk on the NPU every 500 ms, nothing else on the NPU: none (run with --htp-ewake 0 and 1) /
                   2 ms early-wakeup packet 5 ms ahead
  pc0 / pc1:       gmpc m2 on the A78C x4 team every 100 ms: none / team spin 0.5 ms 2 ms ahead"""
import os
STUDY_ROOT = os.environ.get("XPURT_STUDY_ROOT", os.path.expanduser("~/xpurt_studies"))  # study work folders, outside the repo
import sys
W = f"{STUDY_ROOT}/vq_integ"
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))                  # runtime/walker/tools
import xw_table as xt  # noqa: E402


def tab(name, H, epochs, jobs):
    """jobs: (node, units, harts, start_ms)"""
    ents, nodes = [], []
    for j, (node, u, harts, st) in enumerate(jobs):
        ents.append(xt.Entry(id=j, node=node, inst=0, group=0, job=j, u0=0, u1=u, start=st, dur=0.5, rem=0.5, rel=st, dl=H,
                             root=True, cpus=harts, preds=[(j, 1)]))
        if node not in [n[0] for n in nodes]:
            nodes.append((node, node.split("_")[0], H, H))
    # several entries of one node: instance chain
    byn = {}
    for e in ents:
        byn.setdefault(e.node, []).append(e)
    for n, es in byn.items():
        for k, e in enumerate(es):
            e.inst = k
            e.preds = [(es[k - 1].id, 0)] if k else [(es[-1].id, 1)]
            e.job = ents.index(e)
    xt.write_table(f"{W}/tabs/pw/{name}.table", H, epochs, 3, 0.0, nodes, len(ents), ents, comment=f"vq-integ warm primitive {name}")


os.makedirs(f"{W}/tabs/pw", exist_ok=True)
tab("pg0", 100.0, 60, [("m1", 1, [18], 5.0)])
tab("pg1", 100.0, 60, [("wg", 1, [18], 2.0), ("m1", 1, [18], 5.0)])
tab("pg2", 100.0, 60, [("m1", 1, [18], 5.0), ("wg", 1, [18], 30.0), ("wg", 1, [18], 80.0)])
tab("pn0", 500.0, 20, [("svla", 2378, [16], 7.0)])
tab("pn2", 500.0, 20, [("wh", 1, [16], 2.0), ("svla", 2378, [16], 7.0)])
tab("pc0", 100.0, 60, [("m2", 1, [0, 1, 2, 3], 5.0)])
tab("pc1", 100.0, 60, [("wc", 1, [0, 1, 2, 3], 3.0), ("m2", 1, [0, 1, 2, 3], 5.0)])
print("ok")
