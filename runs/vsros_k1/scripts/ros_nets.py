#!/usr/bin/env python3
"""--nets= string for the ROS 2 arm from a K1 spec. Published K1 placement rule
(K1_FIVE_FAMILIES.md 'mix'): the anchor network on hart 0, every other network on hart 4.
Anchor = the aperiodic network (largest width-1 cluster-0 cost if there are several).
Periods in ns; --default (A5): every hart = -1, i.e. no affinity; every declared periodic instance; aperiodic = period 0, num_instances one-shots."""
import json, sys
sys.path.insert(0, "/scratch2/dima/vsros_sweep/k1/scripts")
from mk_specs_k1 import cost
spec = json.load(open(sys.argv[1]))["networks"]
# A5 "default ROS 2": --default = no placement at all (hart -1 -> the harness makes no affinity call)
DEFAULT = "--default" in sys.argv[2:]
ape = [n for n, v in spec.items() if "period" not in v]
anchor = max(ape, key=lambda n: cost(n, "rvv_x60_c0") or 0)
toks = []
for n, v in spec.items():
    hart = -1 if DEFAULT else (0 if n == anchor else 4)
    per = int(round(float(v["period"]) * 1e6)) if "period" in v else 0
    toks.append(f"{n}:{hart}:{per}:{int(v.get('num_instances', 1))}")
print(",".join(toks))
