#!/usr/bin/env python3
"""vq-rt-gantt gate tables: every NPU model of the combined workload once per epoch, back to back on the NPU (hart 16),
whole jobs; with --dump the walker writes each model's last output. Run on the new build (vq-lang htp + skel) and on the
vq-integ2 build (vq-dlm-resident skel) for the models both can run; the parser and support-net outputs are compared
with `htp run` of their own studies' stacks on the same inputs.
  gen_gate.py -> tabs/gate_new.txt, tabs/gate_old.txt, tabs/rt.models, tabs/old.models"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import xw_table as xt  # noqa: E402
from common import W, UNITS, MODELS, NPU  # noqa: E402

os.makedirs(f"{W}/tabs", exist_ok=True)
open(f"{W}/tabs/rt.models", "w").write(MODELS)
old = [l for l in MODELS.splitlines() if not (l.startswith("model q") or l.startswith("model sup@H"))]
open(f"{W}/tabs/old.models", "w").write("\n".join(old) + "\n")


def chain(path, names, epochs=4, warm=1):
    ents, nodes = [], []
    for i, n in enumerate(names):
        nodes.append((n, f"{n}@H", 0.0, 0.0))
        pr = [(i - 1, 0)] if i else [(len(names) - 1, 1)]
        ents.append(xt.Entry(id=i, node=n, inst=0, group=0, job=i, u0=0, u1=UNITS[n], start=float(i), dur=1.0, rem=1.0,
                             rel=0.0, dl=1e3, root=(i == 0), cpus=NPU, preds=pr))
    xt.write_table(path, 0.0, epochs, warm, 0.0, nodes, len(names), ents, comment=f"vq-rt-gantt gate: {' '.join(names)} back to back on the NPU")


base = ["stu", "da2", "da2s", "clips", "vipl"]
chain(f"{W}/tabs/gate_old.txt", base)
chain(f"{W}/tabs/gate_new.txt", base + ["sup", "q0", "qh"])
print("ok")
