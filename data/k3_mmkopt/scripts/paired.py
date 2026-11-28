#!/usr/bin/env python3
"""paired.py [--md OUT]: new-kernel (k3_mmkopt) vs old-kernel (k3_mmrt) board results per (stack, rates, arm):
miss+drop % and resp p99 per node (median over runs), path age p99, util; 'old' from /scratch2/dima/k3_mmrt."""
import collections, glob, json, os, re, statistics, sys
ARMS = ["int1", "int0", "fint1", "fint0", "iso1", "fiso1", "c1", "fixed"]
ARMN = {"int1": "W-int shed", "int0": "W-int noshed", "fint1": "W-int shed FIFO", "fint0": "W-int noshed FIFO",
        "iso1": "W-iso shed", "fiso1": "W-iso shed FIFO", "c1": "c1 (hand)", "fixed": "emu (node table)"}
ORDER = ["loco", "viplanner", "clipseg", "da2_depth_2hz", "smolvla"]
SHORT = {"loco": "loco", "viplanner": "vipl", "clipseg": "clip", "da2_depth_2hz": "da2", "smolvla": "svla"}


def load(root):
    R = collections.defaultdict(list)
    for p in sorted(glob.glob(f"{root}/work/res/*.json")):
        m = re.match(r"([wr])_([A-Z0-9]+)([dr])_([a-z0-9]+)_(\d+)$", os.path.basename(p)[:-5])
        if not m:
            continue
        kind, st, rt, arm, run = m.groups()
        d = json.load(open(p))
        if isinstance(d, list):
            d = d[0]
            nodes = {k: {"miss_or_drop_pct": v["miss_pct"], "resp_ms_p99": v["resp_ms_p99"],
                         "resp_ms_p50": v["resp_ms_med"]} for k, v in d["nodes"].items()}
            pa = d.get("path_age_ms") or {}
            pa = {"p99": pa.get("p99")}
        else:
            nodes, pa = d["nodes"], d.get("path_age_ms") or {}
        u = d.get("cpu_util_pct") or {}
        R[(st, rt, arm)].append({"nodes": nodes, "pa": pa.get("p99"),
                                 "ux": statistics.mean(u[f"cpu{i}"] for i in range(8)) if u else None,
                                 "ua": statistics.mean(u[f"cpu{i}"] for i in range(8, 16)) if u else None})
    return R


def med(v):
    v = [x for x in v if x is not None]
    return statistics.median(v) if v else None


def f(x, nd=1):
    return "-" if x is None else f"{x:.{nd}f}"


NEW, OLD = load("/scratch2/dima/k3_mmkopt"), load("/scratch2/dima/k3_mmrt")
out = []
meets = {}
for st in ["A", "B", "C2"]:
    for rt in "dr":
        keys = [a for a in ARMS if (st, rt, a) in NEW or (st, rt, a) in OLD]
        if not keys:
            continue
        nodes = [n for n in ORDER if any(n in x["nodes"] for a in keys for x in NEW.get((st, rt, a), []) + OLD.get((st, rt, a), []))]
        out.append(f"\n### stack {st}, {'declared' if rt == 'd' else 'reduced'} rates: new kernels / old kernels (median of runs)")
        out.append("| arm | runs new/old | " + " | ".join(f"{SHORT[n]} miss+drop % | {SHORT[n]} p99 ms" for n in nodes)
                   + " | path age p99 ms | util X/A % |")
        out.append("|---|---|" + "---|---|" * len(nodes) + "---|---|")
        for a in keys:
            Ln, Lo = NEW.get((st, rt, a), []), OLD.get((st, rt, a), [])
            cells = []
            allok = bool(Ln)
            for n in nodes:
                g = lambda L, k: med([x["nodes"][n].get(k) for x in L if n in x["nodes"]])
                mn, mo = g(Ln, "miss_or_drop_pct"), g(Lo, "miss_or_drop_pct")
                if mn is None or mn > 0.0:
                    allok = False
                cells.append(f"{f(mn)} / {f(mo)}")
                cells.append(f"{f(g(Ln, 'resp_ms_p99'))} / {f(g(Lo, 'resp_ms_p99'))}")
            pa = f"{f(med([x['pa'] for x in Ln]))} / {f(med([x['pa'] for x in Lo]))}"
            ut = (f"{f(med([x['ux'] for x in Ln]), 0)}/{f(med([x['ua'] for x in Ln]), 0)} / "
                  f"{f(med([x['ux'] for x in Lo]), 0)}/{f(med([x['ua'] for x in Lo]), 0)}")
            out.append(f"| {ARMN[a]} | {len(Ln)}/{len(Lo)} | " + " | ".join(cells) + f" | {pa} | {ut} |")
            meets[(st, rt, a)] = allok
out.append("\nArms with 0 % missed-or-dropped jobs on every node (median of runs), new kernels:")
for (st, rt, a), ok in sorted(meets.items()):
    if ok:
        out.append(f"- stack {st} {'declared' if rt == 'd' else 'reduced'}: {ARMN[a]}")
txt = "\n".join(out)
print(txt)
if "--md" in sys.argv:
    open(sys.argv[sys.argv.index("--md") + 1], "w").write(txt + "\n")
