#!/usr/bin/env python3
"""Board table of the xpurt_memctn campaign (PLAN.md) and the pre-declared decision per spec.

  report.py [--md results/board_table.md]
"""
import argparse
import glob
import json
import os
import statistics

W = "/scratch2/dima/xpurt_memctn/work/res"
K = "/scratch2/dima/k3_mmkopt/work/res"
SR = ["Ad", "Bd", "C2d", "Ar", "Br", "C2r"]
NODES = {"A": ["loco", "viplanner", "clipseg"], "B": ["loco", "viplanner", "smolvla"],
         "C2": ["loco", "viplanner", "clipseg", "da2_depth_2hz"]}
SHORT = {"loco": "loco", "viplanner": "vipl", "clipseg": "clip", "smolvla": "svla", "da2_depth_2hz": "da2"}


def runs(pattern):
    out = []
    for f in sorted(glob.glob(pattern)):
        r = json.load(open(f))
        r = r[0] if isinstance(r, list) else r
        for v in r["nodes"].values():          # reference runs (anarun_ref): nothing is dropped
            v.setdefault("miss_or_drop_pct", v.get("miss_pct"))
        out.append(r)
    return out


def med(rs, node, key):
    v = [r["nodes"][node][key] for r in rs if node in r["nodes"] and r["nodes"][node].get(key) is not None]
    return round(statistics.median(v), 1) if v else None


def summ(rs, nodes):
    out = {n: (med(rs, n, "miss_or_drop_pct"), med(rs, n, "resp_ms_p99")) for n in nodes}
    pa = [r["path_age_ms"]["p99"] for r in rs if r.get("path_age_ms")]
    util = []
    for r in rs:
        u = r.get("cpu_util_pct") or {}
        if u:
            util.append((statistics.mean(u[f"cpu{i}"] for i in range(8)), statistics.mean(u[f"cpu{i}"] for i in range(8, 16))))
    return out, (round(statistics.median(pa), 1) if pa else None), \
        (tuple(round(statistics.median(x[i] for x in util)) for i in (0, 1)) if util else None)


def decide(a, b):
    """W-mc (a) vs other arm (b): PLAN.md rule on per-node medians"""
    pa = max(v[0] for v in a.values() if v[0] is not None)
    pb = max(v[0] for v in b.values() if v[0] is not None)
    if pa <= pb - 1.0:
        return "WIN"
    if pb <= pa - 1.0:
        return "LOSS"
    if pa < 1.0 and pb < 1.0:
        la, lb = a["loco"][0], b["loco"][0]
        if la <= lb - 0.5:
            return "WIN"
        if lb <= la - 0.5:
            return "LOSS"
    return "TIE"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--md")
    A = ap.parse_args()
    L = []
    dec = []
    for sr in SR:
        st = sr[:-1]
        nodes = NODES[st]
        arms = [("W-mc shed FIFO (new)", runs(f"{W}/w_{sr}_fmc1_*.json")),
                ("W-int shed FIFO (rerun)", runs(f"{W}/w_{sr}_fint1_*.json")),
                ("c1 hand (rerun)", runs(f"{W}/r_{sr}_c1_*.json")),
                ("W-int shed FIFO (k3_mmkopt)", runs(f"{K}/w_{sr}_fint1_*.json")),
                ("c1 hand (k3_mmkopt)", runs(f"{K}/r_{sr}_c1_*.json"))]
        L.append(f"\n### {sr} ({'declared' if sr.endswith('d') else 'reduced'} rates)\n")
        L.append("| arm | runs | " + " | ".join(f"{SHORT[n]} miss+drop % | {SHORT[n]} p99 ms" for n in nodes)
                 + " | path age p99 ms | util X/A % |")
        L.append("|---|---|" + "---|---|" * len(nodes) + "---|---|")
        S = {}
        for name, rs in arms:
            if not rs:
                continue
            s, pa, u = summ(rs, nodes)
            S[name] = s
            L.append(f"| {name} | {len(rs)} | " + " | ".join(f"{s[n][0]} | {s[n][1]}" for n in nodes)
                     + f" | {pa} | {u[0]}/{u[1]} |" if u else " | - |")
        mc = S.get("W-mc shed FIFO (new)")
        if mc:
            for other in ("W-int shed FIFO (rerun)", "c1 hand (rerun)"):
                if other in S:
                    dec.append(f"- {sr}: W-mc vs {other}: {decide(mc, S[other])}")
    L.append("\nPre-declared decision (PLAN.md):\n")
    L += dec
    txt = "\n".join(L)
    print(txt)
    if A.md:
        open(A.md, "w").write("# xpurt_memctn board table (median of runs per node)\n" + txt + "\n")


if __name__ == "__main__":
    main()
