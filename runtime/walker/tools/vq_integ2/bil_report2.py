#!/usr/bin/env python3
"""vq-integ2: board-in-the-loop reruns on the fixed build (Q540 fence) + the split arms, vs vq-integ's sessions (racy flag
wait) and the controller's host-CPU runs (modelled latency), same cells / seeds. Split arms: host baseline of the same
planner config where one exists (v4m3s: v4g_cells; n512s: none)."""
import glob, json, os
W = "/scratch2/dima/vq_integ2/results/bil"; O = "/scratch2/dima/vq_integ/results/bil"
H = {"m2": "v3g_N512_H25_D2", "m3v3": "v3g_N512_H25_D4_r2L", "v4m3": "v4g_cells", "v4m3s": "v4g_cells"}
host = {}
for k, f in H.items():
    for e in json.load(open(f"/scratch2/dima/loco_hybrid/ctrl/runs/gmpc/{f}.json"))["episodes"]:
        host[(k, e["kind"], float(e["diff"]), e["seed"])] = e
fmt = lambda e: f"{'S' if e['success'] else ('F' if e['fell'] else 'T')} {e['x']:.2f} m {e['speed']:.3f}"
print("| config | kw | cell | seed | board (fixed): S/F/T, x, speed | plan latency med / p90 / p99 ms (n) | ticks of delay | vq-integ board (racy) | changed | host modelled |")
print("|---|---|---|---|---|---|---|---|---|---|")
summ = []
for f in sorted(glob.glob(f"{W}/*_kw*.json")):
    tag = os.path.basename(f)[:-5]; cfg, kw = tag.split("_")[0], tag.split("_")[1][2:]
    old = {}
    if os.path.exists(f"{O}/{tag}.json"):
        old = {(e["cell"][0], e["seed"]): e for e in json.load(open(f"{O}/{tag}.json"))["episodes"]}
    for e in json.load(open(f))["episodes"]:
        L = e["board_lat_ms"]; h = host.get((cfg, e["cell"][0], float(e["cell"][1]), e["seed"])); o = old.get((e["cell"][0], e["seed"]))
        ch = "-" if not o else ("outcome" if (o["success"], o["fell"]) != (e["success"], e["fell"]) else ("x" if abs(o["x"] - e["x"]) > 0.05 else "no"))
        summ.append((tag, e["seed"], ch))
        print(f"| {cfg} | {kw} | {e['cell'][0]} {e['cell'][1]} | {e['seed']} | {fmt(e)} | {L['median']:.1f} / {L['p90']:.1f} / {L['p99']:.1f} ({L['n']}) | "
              f"{e['delays']} | {fmt(o) if o else '-'} | {ch} | {fmt(h) if h else '-'} |")
import collections
print("\nchanged vs vq-integ:", dict(collections.Counter(c for _, _, c in summ)))
