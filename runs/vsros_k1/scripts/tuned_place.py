#!/usr/bin/env python3
"""A6 tuned-ROS 2 placement for one K1 spec (documented rule, no search).
  tuned_place.py <spec.json> [--json out.json]   -> prints the --nets string (name:hart:period_ns:inst:width)
Candidates: cluster 0 (harts 0-3) / cluster 1 (harts 4-7) x width 1/2/4, aligned blocks.
Isolated time = sum of per-dispatch medians of the isolated profile at that (cluster, width): width 1 from
the XPU-RT solver's profiles (gen_k1c), widths 2/4 from tuned/profile (MB_CORES + MB_SHARD_FACTOR builds).
Preferred = smallest time; ties -> smaller width, then cluster 0. Assign longest preferred time first:
free aligned block of the preferred (cluster, width); else halve the width on that cluster while a free
aligned block exists; else the other cluster's fastest candidate with a free aligned block; else share the
aligned block of the preferred candidate with the least assigned preferred time."""
import csv, glob, json, sys
import os
# env GEN (XPU-RT gen root, default gen_k1c) and TUNED (tuned tree, default tuned): A11 reruns use gen_k1c_a8 / tuned_a8
XP = f"/scratch2/dima/vsros_sweep/k1/xpurt/{os.environ.get('GEN', 'gen_k1c')}/profile"
TP = f"/scratch2/dima/vsros_sweep/k1/{os.environ.get('TUNED', 'tuned')}/profile"
CL = {0: [0, 1, 2, 3], 1: [4, 5, 6, 7]}

def iso(m, c, w):
    if w == 1:
        g = glob.glob(f"{XP}/rvv_x60_c{c}/spacemit_x60/{m}/{m}.*/*/topo_0/results.csv")
    else:
        harts = CL[c][:w]
        g = glob.glob(f"{TP}/*/spacemit_x60/{m}/{m}.*/*/topo_{'_'.join(map(str, harts))}/results.csv")
    if not g:
        raise SystemExit(f"no profile for {m} cluster {c} width {w}")
    return sum(float(r["mean_time"]) for r in csv.DictReader(open(g[0])))

def blocks(c, w):
    h = CL[c]
    return [tuple(h[i:i + w]) for i in range(0, 4, w)]

def main():
    spec = json.load(open(sys.argv[1]))["networks"]
    cand = {m: {(c, w): iso(m, c, w) for c in (0, 1) for w in (1, 2, 4)} for m in spec}
    pref = {m: min(cand[m], key=lambda k: (round(cand[m][k], 9), k[1], k[0])) for m in spec}
    used, load, place = set(), {}, {}
    for m in sorted(spec, key=lambda m: -cand[m][pref[m]]):
        c, w = pref[m]
        choice = None
        ww = w
        while ww >= 1 and choice is None:
            for b in blocks(c, ww):
                if not used & set(b):
                    choice = (c, b); break
            ww //= 2
        if choice is None:
            oc = 1 - c
            for (cc, w2) in sorted([k for k in cand[m] if k[0] == oc], key=lambda k: (cand[m][k], k[1])):
                for b in blocks(cc, w2):
                    if not used & set(b):
                        choice = (cc, b); break
                if choice: break
        shared = False
        if choice is None:
            b = min(blocks(c, w), key=lambda b: load.get(b, 0.0))
            choice = (c, b); shared = True
        cc, b = choice
        used |= set(b); load[b] = load.get(b, 0.0) + cand[m][pref[m]]
        place[m] = {"cluster": cc, "harts": list(b), "width": len(b), "shared": shared,
                    "preferred": {"cluster": pref[m][0], "width": pref[m][1]},
                    "iso_ms": round(cand[m][(cc, len(b))], 4),
                    "candidates_ms": {f"c{k[0]}w{k[1]}": round(v, 4) for k, v in cand[m].items()}}
    toks = []
    for m, v in spec.items():
        per = int(round(float(v["period"]) * 1e6)) if "period" in v else 0
        p = place[m]
        toks.append(f"{m}:{p['harts'][0]}:{per}:{int(v.get('num_instances', 1))}:{p['width']}")
    if "--json" in sys.argv:
        json.dump(place, open(sys.argv[sys.argv.index("--json") + 1], "w"), indent=1)
    print(",".join(toks))

if __name__ == "__main__":
    main()
