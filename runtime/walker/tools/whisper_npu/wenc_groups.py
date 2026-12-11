#!/usr/bin/env python3
"""whisper-npu: cut the Whisper encoder plan (t750l, 79 ops) into ~TARGET ms op-range groups at safe cuts (as
vq-rt-gantt-hs sup_groups.py): inputs = `htp cutmap` and `htp run --prof` of the plan on the walker's htp stack (w01).
Units: 0 = input glue, op i = unit i + 1, 80 = output glue (in the last group).
  wenc_groups.py CUT.txt PROF.txt [TARGET_MS=1.0] -> W/tabs/groups.json {"wenc": [[u0, u1], ...], "wenc_est_ms": [...]}"""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import W, WENC_UNITS  # noqa: E402

ms = [float(l.split()[5]) for l in open(sys.argv[2]) if l.startswith("PROFOP")]
cm = {int(l.split()[1]): int(l.split()[3]) for l in open(sys.argv[1]) if l.startswith("CUT")}
tgt = float(sys.argv[3]) if len(sys.argv) > 3 else 1.0
assert len(ms) == WENC_UNITS - 2, len(ms)
allowed = [i for i in range(1, len(ms)) if cm.get(i, 1) == 0]
pre = [0.0]
for x in ms:
    pre.append(pre[-1] + x)
T = pre[-1]
G = max(1, round(T / tgt))
cuts, last = [], 0
for k in range(1, G):
    cand = [i for i in allowed if i > last]
    b = min(cand, key=lambda i: abs(pre[i] - T * k / G))
    if b in cuts:
        continue
    cuts.append(b); last = b
b = [0] + cuts + [len(ms)]
grp = [[0 if g == 0 else 1 + b[g], 1 + b[g + 1] if g < len(b) - 2 else WENC_UNITS] for g in range(len(b) - 1)]
est = [round(pre[b[g + 1]] - pre[b[g]], 4) for g in range(len(b) - 1)]
json.dump({"wenc": grp, "wenc_est_ms": est, "total_est_ms": round(T, 4), "target_ms": tgt}, open(f"{W}/tabs/groups.json", "w"), indent=1)
print(len(grp), grp, est, round(T, 3))
