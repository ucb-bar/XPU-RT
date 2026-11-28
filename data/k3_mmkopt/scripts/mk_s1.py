import sys
sys.path.insert(0, "/scratch2/dima/k3_mmkopt/scripts")
from common import *  # noqa
import mm_tools as mt
names = []
for m in MODELS:
    for k in "XA":
        ents = mt.chain_entries(m, [(0, nunits(m))], mt.cpus_of(k, 8), root_gate=False)
        ents[0].preds = [(0, 1)]
        p = f"tabs/ot_{m}_{k}8.txt"
        mt.write_table(f"{UP}/{p}", 0.0, 5, 1, 0.0, [(m, m, 0.0, 0.0)], 1, ents, comment="whole job, per-unit timing")
        names.append(p)
print(",".join(names))
