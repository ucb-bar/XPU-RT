#!/usr/bin/env python3
"""Aggregate pass-6 memctn runs (res/*.json): per arm node medians, PLAN.md decision rule, predictions vs measured.
  agg.py [--md OUT.md] ; also writes work/agg.json"""
import glob, json, statistics, sys, os
M = "/scratch2/dima/k3_kernopt6/memctn"
SR = ["Ad", "Bd", "C2d", "Ar", "Br", "C2r"]
ARMS = [("mc", "w_{sr}_fmc1"), ("int", "w_{sr}_fint1"), ("c1", "r_{sr}_c1"), ("mcold", "w_{sr}_fmcold1")]
STUDY = {"mc": "/scratch2/dima/xpurt_memctn/work/res/w_{sr}_fmc1", "int": "/scratch2/dima/xpurt_memctn/work/res/w_{sr}_fint1",
         "c1": "/scratch2/dima/xpurt_memctn/work/res/r_{sr}_c1"}
P5 = {"mc": "/scratch2/dima/k3_kernopt5/memctn/res/w_{sr}_fmc1", "int": "/scratch2/dima/k3_kernopt5/memctn/res/w_{sr}_fint1",
      "c1": "/scratch2/dima/k3_kernopt5/memctn/res/r_{sr}_c1"}
SH = {"loco": "loco", "viplanner": "vipl", "clipseg": "clip", "smolvla": "svla", "da2_depth_2hz": "da2"}

def load(pref):
    runs = []
    for f in sorted(glob.glob(pref + "_[0-9].json")):
        d = json.load(open(f))
        if isinstance(d, list): d = d[0]
        nodes = {}
        for n, v in d["nodes"].items():
            md = v.get("miss_or_drop_pct", v.get("miss_pct"))
            nodes[n] = (md, v.get("resp_ms_p99"))
        runs.append(dict(name=os.path.basename(f)[:-5], nodes=nodes, path=d.get("path_age_ms", {}).get("p99")))
    return runs

def summ(runs):
    if not runs: return None
    out = {}
    for n in runs[0]["nodes"]:
        a = [r["nodes"][n][0] for r in runs if n in r["nodes"]]
        p = [r["nodes"][n][1] for r in runs if n in r["nodes"] and r["nodes"][n][1] is not None]
        out[n] = dict(med=statistics.median(a), runs=a, p99=round(statistics.median(p), 1) if p else None)
    return out

def primary(s):
    return max(v["med"] for v in s.values())

def verdict(a, b):
    """PLAN.md: a (W-mc) vs b"""
    pa, pb = primary(a), primary(b)
    if pa <= pb - 1: return "WIN"
    if pb <= pa - 1: return "LOSE"
    if pa < 1 and pb < 1:
        la, lb = a["loco"]["med"], b["loco"]["med"]
        if la <= lb - 0.5: return "WIN"
        if lb <= la - 0.5: return "LOSE"
    return "TIE"

def fmt(s):
    return "; ".join(f"{SH.get(n, n)} {v['med']:.1f} ({', '.join(f'{x:.1f}' for x in v['runs'])}), p99 {v['p99']}" for n, v in sorted(s.items()))

res = {}
for sr in SR:
    for arm, pat in ARMS:
        s = summ(load(f"{M}/res/" + pat.format(sr=sr)))
        if s: res[f"{arm}_{sr}"] = s
    for arm, pat in STUDY.items():
        s = summ(load(pat.format(sr=sr)))
        if s: res[f"study_{arm}_{sr}"] = s
    for arm, pat in P5.items():
        s = summ(load(pat.format(sr=sr)))
        if s: res[f"p5_{arm}_{sr}"] = s
json.dump(res, open(f"{M}/work/agg.json", "w"), indent=1)
L = []
L.append("| SR | arm | runs | node: median missed-or-dropped % (per run), median response p99 ms |")
L.append("|---|---|---|---|")
for sr in SR:
    for arm, _ in ARMS:
        s = res.get(f"{arm}_{sr}")
        if s: L.append(f"| {sr} | {arm} | {len(next(iter(s.values()))['runs'])} | {fmt(s)} |")
L.append("")
L.append("| SR | W-mc worst node | W-int worst node | c1 worst node | W-mc old tables worst node | W-mc vs W-int | W-mc vs c1 | W-mc new vs W-mc old tables |")
L.append("|---|---|---|---|---|---|---|---|")
for sr in SR:
    g = lambda a: res.get(f"{a}_{sr}")
    def w(s):
        if not s: return "-"
        n = max(s, key=lambda k: s[k]["med"]); return f"{SH.get(n,n)} {s[n]['med']:.1f}"
    mc = g("mc")
    v1 = verdict(mc, g("int")) if mc and g("int") else "-"
    v2 = verdict(mc, g("c1")) if mc and g("c1") else "-"
    v3 = verdict(mc, g("mcold")) if mc and g("mcold") else "-"
    L.append(f"| {sr} | {w(mc)} | {w(g('int'))} | {w(g('c1'))} | {w(g('mcold'))} | {v1} | {v2} | {v3} |")
L.append("")
# predictions vs measured
pred = json.load(open(f"{M}/work/pred6.json"))
L.append("| SR | node | W-mc new: pred nom / tail -> measured | W-int new: pred nom / tail -> measured | W-mc old tables (new profiles): pred nom / tail -> measured |")
L.append("|---|---|---|---|---|")
def cell(pk, mk, sr, n):
    pn, pt, m = pred.get(f"{pk}_nom_{sr}", {}).get(n), pred.get(f"{pk}_tail_{sr}", {}).get(n), res.get(f"{mk}_{sr}", {}).get(n)
    if not pn: return "-"
    ms = f"{m['med']:.1f} % / p99 {m['p99']}" if m else "not run"
    return f"{pn['miss_or_drop_pct']} / {pt['miss_or_drop_pct']} % (p99 {pn['resp_p99']} / {pt['resp_p99']}) -> {ms}"
for sr in SR:
    for n in sorted(pred[f"mc_new_nom_{sr}"]):
        L.append(f"| {sr} | {SH.get(n,n)} | {cell('mc_new','mc',sr,n)} | {cell('int_new','int',sr,n)} | {cell('mcold_newprof','mcold',sr,n)} |")
txt = "\n".join(L)
print(txt)
if "--md" in sys.argv: open(sys.argv[sys.argv.index("--md") + 1], "w").write(txt + "\n")
