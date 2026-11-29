#!/usr/bin/env python3
"""report.py [--md OUT]: aggregate work/res/*.json by (stack, rates, arm): medians over runs [min..max]."""
import collections, glob, json, os, re, statistics, sys
R = collections.defaultdict(list)
for p in sorted(glob.glob("/scratch2/dima/k3_mmkopt/work/res/*.json")):
    n = os.path.basename(p)[:-5]
    m = re.match(r"([wr])_([A-Z0-9]+)([dr])_([a-z0-9]+)_(\d+)$", n)
    if not m:
        continue
    kind, st, rt, arm, run = m.groups()
    d = json.load(open(p))
    if isinstance(d, list):
        d = d[0]
        nodes = {}
        for k, v in d["nodes"].items():
            nodes[k] = {"jobs": v["jobs"], "miss_pct": v["miss_pct"], "drop_pct": 0.0, "miss_or_drop_pct": v["miss_pct"],
                        "resp_ms_p50": v["resp_ms_med"], "resp_ms_p99": v["resp_ms_p99"],
                        "start_jitter_ms_sd": v.get("start_jitter_ms_sd")}
        pa = d.get("path_age_ms") or {}
        pa = {"p50": pa.get("med"), "p99": pa.get("p99")}
    else:
        nodes, pa = d["nodes"], d.get("path_age_ms") or {}
    u = d.get("cpu_util_pct") or {}
    ux = statistics.mean(u[f"cpu{i}"] for i in range(8)) if u else None
    ua = statistics.mean(u[f"cpu{i}"] for i in range(8, 16)) if u else None
    armname = {"c1": "c1 (hand, node procs)", "fixed": "emu (node table, procs)"}.get(arm, arm)
    if kind == "w":
        armname = {"iso1": "W-iso shed", "iso0": "W-iso noshed", "int1": "W-int shed", "int0": "W-int noshed",
                   "fiso1": "W-iso shed FIFO", "fint1": "W-int shed FIFO", "fint0": "W-int noshed FIFO"}[arm]
    R[(st, rt, armname)].append({"nodes": nodes, "pa": pa, "ux": ux, "ua": ua})
ORDER = ["loco", "viplanner", "clipseg", "da2_depth_2hz", "smolvla"]
def agg(vals):
    vals = [v for v in vals if v is not None]
    if not vals:
        return "-"
    md = statistics.median(vals)
    return f"{md:.1f}" if min(vals) == max(vals) else f"{md:.1f} [{min(vals):.1f}..{max(vals):.1f}]"
out = []
for (st, rt, arm) in sorted(R, key=lambda k: (k[0], k[1], k[2])):
    L = R[(st, rt, arm)]
    out.append(f"\n### stack {st} rates {'declared' if rt == 'd' else 'reduced'} | {arm} | runs {len(L)}")
    out.append("| node | miss % (late) | dropped % | miss+drop % | resp p50 ms | resp p99 ms | loco jitter sd ms |")
    out.append("|---|---|---|---|---|---|---|")
    for n in ORDER:
        if n not in L[0]["nodes"]:
            continue
        g = lambda k: agg([x["nodes"][n].get(k) for x in L if n in x["nodes"]])
        out.append(f"| {n} | {g('miss_pct')} | {g('drop_pct')} | {g('miss_or_drop_pct')} | {g('resp_ms_p50')} | "
                   f"{g('resp_ms_p99')} | {g('start_jitter_ms_sd') if n == 'loco' else ''} |")
    out.append(f"path age p50/p99 ms: {agg([x['pa'].get('p50') for x in L])} / {agg([x['pa'].get('p99') for x in L])};"
               f" util % X100 {agg([x['ux'] for x in L])}, A100 {agg([x['ua'] for x in L])}")
txt = "\n".join(out)
print(txt)
if "--md" in sys.argv:
    open(sys.argv[sys.argv.index("--md") + 1], "w").write(txt + "\n")
