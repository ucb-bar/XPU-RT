#!/usr/bin/env python3
"""Observation sets for the memory-contention model (xpurt_memctn).

  obs.py co      -> BULK/obs_co.pkl      co-run traces of k3_mmkopt (victim chain + aggressor chain, SCHED_OTHER)
  obs.py walker  -> BULK/obs_walker.pkl  every k3_mmkopt walker board run (W-iso / W-int, shed 0/1, FIFO or not)
  obs.py mc DIR TABDIR OUT               own co-run sets (scripts/mkco.py tables + traces fetched into DIR)

An observation is one executed dispatch instance (status 0): model, group, kind, width, cpus, start/end (ms from the
trace origin), and the other instances that overlapped it (index into the same list). Each list is one trace.
"""
import collections
import glob
import os
import pickle
import re
import sys

import numpy as np

sys.path.insert(0, "/scratch2/dima/k3_mmkopt/modelblaster/harness_k3ir")
import mm_tools as mt  # noqa: E402

BULK = "/scratch/dima/xpurt_memctn_bulk"
KM = "/scratch2/dima/k3_mmkopt"


def load_trace(csv_path, table_path, warm_epochs=1, models_of_nodes=None):
    T = mt.read_table(table_path)
    ents = {e["id"]: e for e in T["ents"]}
    node_model = [n[1] for n in T["nodes"]]
    if models_of_nodes:
        node_model = [models_of_nodes.get(n[0], n[1]) for n in T["nodes"]]
    import pandas as pd
    a = pd.read_csv(csv_path, usecols=["entry", "epoch", "start_ns", "end_ns", "status"])[
        ["entry", "epoch", "start_ns", "end_ns", "status"]].to_numpy(np.int64)
    keep = (a[:, 4] == 0) & (a[:, 1] >= warm_epochs)
    a = a[keep]
    t0 = a[:, 2].min()
    inst = []
    for eid, ep, s, e, _st in a:
        en = ents[int(eid)]
        cp = tuple(en["cpus"])
        m = node_model[en["node"]]
        m = m[:-2] if m.endswith("_b") else m
        inst.append((m, int(en["group"]), "X" if cp[0] < 8 else "A", len(cp), cp, (s - t0) / 1e6, (e - t0) / 1e6,
                     int(en["node"]), int(ep), int(en["job"])))
    return inst


def overlaps(inst):
    """for each instance: list of (j, overlap_ms) of other instances overlapping it"""
    n = len(inst)
    s = np.array([x[5] for x in inst])
    e = np.array([x[6] for x in inst])
    order = np.argsort(s)
    out = [[] for _ in range(n)]
    active = []
    for i in order:
        if len(active) > 8:
            active = [j for j in active if e[j] > s[i]]
        else:
            active = [j for j in active if e[j] > s[i]]
        for j in active:
            ov = min(e[i], e[j]) - s[i]
            if ov > 0:
                out[i].append((j, ov))
                out[j].append((i, ov))
        active.append(i)
    return out


def build(pairs):
    sets = []
    for name, csvp, tabp in pairs:
        try:
            inst = load_trace(csvp, tabp)
        except Exception as ex:      # noqa: BLE001
            print("skip", name, ex)
            continue
        sets.append({"name": name, "inst": inst, "ov": overlaps(inst)})
        print(name, len(inst))
    return sets


def main():
    what = sys.argv[1]
    if what == "co":
        pairs = []
        for c in sorted(glob.glob(f"{BULK}/co_traces/co/co_*.csv")):
            n = os.path.basename(c)[:-4]
            pairs.append((n, c, f"{KM}/board/up/tabs/co/{n}.txt"))
        out = f"{BULK}/obs_co.pkl"
    elif what == "walker":
        pairs = []
        for d in sorted(glob.glob(f"{KM}/work/board/w_*")):
            n = os.path.basename(d)
            t = re.sub(r"^w_([A-Z0-9]+[dr])_f?(iso|int)[01]_[0-9]+$", r"w_\2_\1", n)
            pairs.append((n, f"{d}/{n}.0.csv", f"{KM}/board/up/tabs/{t}.txt"))
        out = f"{BULK}/obs_walker.pkl"
    else:
        d, tabdir, out = sys.argv[2], sys.argv[3], sys.argv[4]
        pairs = []
        for c in sorted(glob.glob(f"{d}/**/*.csv", recursive=True)):
            n = os.path.basename(c)[:-4]
            n2 = re.sub(r"\.0$", "", n)
            tp = f"{tabdir}/{n2}.txt"
            if os.path.exists(tp):
                pairs.append((n2, c, tp))
    sets = build(pairs)
    pickle.dump(sets, open(out, "wb"))
    print("wrote", out, len(sets))


if __name__ == "__main__":
    main()
