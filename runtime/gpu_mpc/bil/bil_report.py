#!/usr/bin/env python3
"""vq-integ: board-in-the-loop sessions vs the controller's host-CPU gmpc runs (modelled latency), same cells / seeds."""
import os
STUDY_ROOT = os.environ.get("XPURT_STUDY_ROOT", os.path.expanduser("~/xpurt_studies"))  # study work folders, outside the repo
import glob
import json
import numpy as np
W = f"{STUDY_ROOT}/vq_integ/results/bil"
H = {"m2": "v3g_N512_H25_D2", "m3v3": "v3g_N512_H25_D4_r2L", "v4m3": "v4g_cells"}
host = {}
for k, f in H.items():
    d = json.load(open(f"{STUDY_ROOT}/loco_hybrid/ctrl/runs/gmpc/{f}.json"))
    for e in d["episodes"]:
        host[(k, e["kind"], float(e["diff"]), e["seed"])] = e
print("| config | keep-warm | cell | seed | board: success / fell / x m / speed m/s | board plan latency median / p90 / p99 ms (n) | ticks of delay (count) | host modelled: success / fell / x / speed |")
print("|---|---|---|---|---|---|---|---|")
for f in sorted(glob.glob(f"{W}/*_kw*.json")):
    tag = f.rsplit("/", 1)[1][:-5]; cfg, kw = tag.split("_")[0], tag.split("_")[1][2:]
    for e in json.load(open(f))["episodes"]:
        L = e["board_lat_ms"]; h = host.get((cfg, e["cell"][0], float(e["cell"][1]), e["seed"]))
        hs = f"{h['success']} / {h['fell']} / {h['x']:.2f} / {h['speed']:.3f}" if h else "-"
        print(f"| {cfg} | {kw} | {e['cell'][0]} {e['cell'][1]} | {e['seed']} | {e['success']} / {e['fell']} / {e['x']:.2f} / {e['speed']:.3f} | "
              f"{L['median']:.1f} / {L['p90']:.1f} / {L['p99']:.1f} ({L['n']}) | {e['delays']} | {hs} |")
