#!/usr/bin/env python3
"""A12b A10 arm (vendor QNN kernels + XPU-RT walker): periodic, concurrent HTP-lane profiles.

  a10_prof.py tables NAME NETS(comma) LANES     -> a10x/prof/NAME/{models.txt, tables/, tables.list}
  a10_prof.py parse NAME                         -> a10x/prof/NAME/profile.json  {net: {"H": {"1": [ms]}}}

One table per network: the network's job on HTP lane 0 (hart 16) released once per period P = 250 ms (REPORT 14
periodic form), and the same network on lanes 1..LANES-1 (harts 17, 19, ...) as separate QNN graph instances
(models NET_bK@H, same context) released at the same instant, so every measured call runs with the other lanes busy
(HMX / VTCM contention in the profile). 12 epochs, 2 warm. MLP (ORT) networks: B / L kinds, one job per period.
"""
import json, os, sys

A = "/scratch2/dima/vsros_sweep/a9_ventuno"
sys.path.insert(0, f"{A}/modelblaster/harness_k3ir")
import mm_tools as mt  # noqa: E402
import vq_tools as vt  # noqa: E402

LANE_HARTS = [16, 17, 19, 20, 21, 22, 23]
cmd, name = sys.argv[1], sys.argv[2]
W = f"{A}/a10x/prof/{name}"
if cmd == "tables":
    nets, L = sys.argv[3].split(","), int(sys.argv[4])
    os.makedirs(f"{W}/tables", exist_ok=True)
    src = [l for l in open(f"{A}/a10x/models.txt") if l.startswith("model ")]
    lines, names = [], []
    for n in nets:
        hl = [l for l in src if l.split()[1] == f"{n}@H"]
        cl = [l for l in src if l.split()[1] in (f"{n}@B", f"{n}@L")]
        lines += hl + cl
        if hl:
            for k in range(1, L):
                w = hl[0].split()
                lines.append(" ".join([w[0], f"{n}_b{k}@H"] + w[2:]) + "\n")
            P = 250.0
            ents, nodes = [], []
            for k in range(L):
                node = n if k == 0 else f"{n}_b{k}"
                e = mt.chain_entries(node, [[0, 2]], [LANE_HARTS[k]], job_base=k, eid_base=len(ents), start=0.0,
                                     period=P, D=P, root_gate=True)
                e[0].preds = [(e[0].id, 1)]
                ents += e
                nodes.append((node, node, P, P))
            tn = f"prof_{n}_H1"
            mt.write_table(f"{W}/tables/{tn}.txt", P, 12, 2, 0.0, nodes, L, ents,
                           comment=f"A12b concurrent periodic profile {n} on lane 0 with {L - 1} other lanes busy")
            names.append(f"tables/{tn}.txt")
        for kind, base in (("B", 0), ("L", 4)):
            if kind in vt.CORES and not vt.CORES[kind]:
                continue
            if any(l.split()[1] == f"{n}@{kind}" for l in cl):
                e = mt.chain_entries(n, [[0, 1]], [vt.CORES[kind][0] if kind in vt.CORES else base], start=0.0,
                                     period=250.0, D=250.0, root_gate=True)
                e[0].preds = [(0, 1)]
                tn = f"prof_{n}_{kind}1"
                mt.write_table(f"{W}/tables/{tn}.txt", 250.0, 12, 2, 0.0, [(n, n, 250.0, 250.0)], 1, e)
                names.append(f"tables/{tn}.txt")
    open(f"{W}/models.txt", "w").write("".join(lines))
    open(f"{W}/tables.list", "w").write(",".join(names) + "\n")
    print(",".join(names))
elif cmd == "parse":
    import re
    tabs = open(f"{W}/tables.list").read().strip().split(",")
    out = {}
    for i, t in enumerate(tabs):
        m = re.match(r"prof_(.+)_([BLH])1\.txt$", os.path.basename(t))
        n, kind = m.group(1), m.group(2)
        rows = mt.trace_rows(f"{W}/tr.{i}.csv")
        per, _, _ = mt.group_times(rows, 2, node=n)
        out.setdefault(n, {})[kind] = {"1": [round(x, 4) for x in per]}
    json.dump(out, open(f"{W}/profile.json", "w"), indent=1)
    print({n: {k: round(sum(v["1"]), 3) for k, v in d.items()} for n, d in out.items()})
