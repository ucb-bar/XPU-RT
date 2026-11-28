import sys, json
sys.path.insert(0, "/scratch2/dima/k3_mmkopt/scripts"); sys.path.insert(0, "/scratch2/dima/k3_mmkopt/modelblaster/harness_k3ir/tests_mm")
from common import *  # noqa
import mm_tools as mt
import test_walker_host as th
G = json.load(open("/scratch2/dima/k3_mmkopt/work/groups.json"))
nx, na = [], []
for m in MODELS:
    gr = G[m]["groups"]
    for tag, alt in (("x4", False), ("alt", True)):
        ents = mt.chain_entries(m, gr, [0, 1, 2, 3], root_gate=False)
        if alt:
            for e in ents:
                if e.group % 2:
                    e.cpus = [8, 9, 10, 11]
        ents[0].preds = [(len(gr) - 1, 1)]
        p = f"tabs/num_{tag}_{m}.txt"
        mt.write_table(f"{UP}/{p}", 0.0, 2, 0, 0.0, [(m, m, 0.0, 0.0)], 1, ents, comment="numerics check")
        (na if alt else nx).append(p)
# FIFO stress: random list-scheduled synthetic tables on X0-3 + A8-11, many short epochs
fs = []
for s in range(4):
    p = f"tabs/fifo_synth{s}.txt"
    th.synth_table(f"{UP}/{p}", 10.0, 300, 1, 100 + s)
    fs.append(p)
open(f"{UP}/synth_models.txt", "w").write("model sa synth 0 0 8 4000\nmodel sb synth 0 0 6 20000\nmodel sc synth 0 0 4 100000\n")
print(",".join(nx)); print(",".join(na)); print(",".join(fs))
