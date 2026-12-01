#!/usr/bin/env python3
"""Tables of the Zephyr walker test app (4 harts, one kind): random list-scheduled synth tables (the generator of
ModelBlaster harness_k3ir/tests_mm/test_walker_host.py on harts 0-3), an S8 lane table, a one-shot table and a
codegen table with MMTABLE 3 impl fields.  gen_tables.py OUTDIR"""
import os
import random
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "tools"))
import xw_table as xt  # noqa: E402

OUT = sys.argv[1]
HARTS = [0, 1, 2, 3]
BLOCKS = [[0], [1], [2], [3], [0, 1], [2, 3], [0, 1, 2, 3]]


def synth_table(path, H, epochs, warm, seed, lanes=None, units=None, dur=None, models=("sa", "sb", "sc")):
    rnd = random.Random(seed)
    nodes = [("na", models[0], H / 4, H / 4), ("nb", models[1], H / 2, H / 2), ("nc", models[2], H, H)]
    units = units or {models[0]: 8, models[1]: 6, models[2]: 4}
    groups = {models[0]: [(0, 3), (3, 6), (6, 8)], models[1]: [(0, 2), (2, 6)], models[2]: [(0, 4)]}
    dur = dur or {models[0]: 0.3, models[1]: 0.8, models[2]: 2.0}
    free = {c: 0.0 for c in HARTS}
    ents, njobs, last, jobs = [], 0, {}, []
    for name, model, P, D in nodes:
        for inst in range(int(round(H / P))):
            jobs.append((inst * P, name, model, inst, P, D))
    jobs.sort()
    ninst = {n[0]: int(round(H / n[2])) for n in nodes}
    for rel, name, model, inst, P, D in jobs:
        t = rel
        gr = groups[model]
        d = [dur[model] * (u1 - u0) / gr[-1][1] for u0, u1 in gr]
        for g, (u0, u1) in enumerate(gr):
            lane = lanes and name in lanes
            b = [rnd.choice(HARTS)] if lane else rnd.choice(BLOCKS)
            st = max([t] + ([] if lane else [free[c] for c in b]))
            if not lane:
                for c in b:
                    free[c] = st + d[g]
            preds = [(len(ents) - 1, 0)] if g else []
            ents.append(xt.Entry(id=len(ents), node=name, inst=inst, group=g, job=njobs, u0=u0, u1=u1, start=st,
                                 dur=d[g], rem=sum(d[g:]), rel=rel, dl=rel + D, root=(g == 0), cpus=b, preds=preds))
            t = st + d[g]
        last[(name, inst)] = len(ents) - 1
        njobs += 1
    for e in ents:
        if e.group == 0:
            e.preds.append((last[(e.node, e.inst - 1)], 0) if e.inst > 0 else (last[(e.node, ninst[e.node] - 1)], 1))
    xt.write_table(path, H, epochs, warm, 0.0, nodes, njobs, ents, lanes=lanes)
    return ents


synth_table(f"{OUT}/t_synth_cyclic.txt", 40.0, 6, 1, 1)
synth_table(f"{OUT}/t_synth_lanes.txt", 40.0, 6, 1, 2, lanes={"na": 1})
# one-shot (FireSim's current harness): one pass, no gates; generated gated, then hyper 0 / epochs 1 (the cross-epoch
# edges, epoch offset 1, are inactive in epoch 0)
synth_table(f"{OUT}/t_oneshot.txt", 40.0, 1, 0, 3)
txt = open(f"{OUT}/t_oneshot.txt").read().replace("hyper_ms 40.000000 epochs 1 warm 0", "hyper_ms 0.000000 epochs 1 warm 0")
open(f"{OUT}/t_oneshot.txt", "w").write(txt)
# codegen: models toy (6 dispatches, impl 0 and 1) and toy2 (4 dispatches); impl alternates per job; every node's job
# k waits for its job k-1 (one buffer set per node); H 40 ms, 4 epochs
ents = synth_table(f"{OUT}/t_codegen.txt", 40.0, 4, 1, 4, units={"toy": 8, "toy2": 6, "toy3": 4},
                   models=("toy", "toy2", "toy3"))
T = xt.read_table(f"{OUT}/t_codegen.txt")
for e in ents:
    e.impl = e.job % 2 if e.node == "na" else 0
xt.write_table(f"{OUT}/t_codegen.txt", 40.0, 4, 1, 0.0, [("na", "toy", 10.0, 10.0), ("nb", "toy2", 20.0, 20.0),
                                                         ("nc", "toy3", 40.0, 40.0)], T["jobs"], ents, version=3)
