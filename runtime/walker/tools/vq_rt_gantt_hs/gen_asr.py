#!/usr/bin/env python3
"""vq-rt-gantt-hs: ASR-under-load tables from the reactive ASR table LA (R2 20 Hz frames + whisper tiny.en at t = 0 on the
A78C x4; 5 frames = 1 s): AS4 = LA as is, AS3 = the ASR on A78C 0-2 only (the NPU proxy goes to A78C 3 in that run);
20 epochs after 1 warm, so 20 ASR samples under the high-rate NPU load.  gen_asr.py -> W/tabs/as/AS{4,3}.table"""
import os, re, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import W  # noqa: E402

src = open(f"{W}/tabs/rt/LA.table").read().splitlines()
os.makedirs(f"{W}/tabs/as", exist_ok=True)
names = [l.split()[1] for l in src if l.startswith("node ")]
ai = names.index("asr")
for v, cpus in (("AS4", "4 0 1 2 3"), ("AS3", "3 0 1 2")):
    out = []
    for l in src:
        if l.startswith("hyper_ms"):
            l = re.sub(r"epochs \d+ warm \d+", "epochs 21 warm 1", l)
        elif l.startswith("e ") and int(l.split()[2]) == ai:
            assert " 1 4 0 1 2 3 " in l, l
            l = l.replace(" 1 4 0 1 2 3 ", f" 1 {cpus} ")
        elif l.startswith("#"):
            l = f"# vq-rt-gantt-hs {v}: ASR under the high-rate NPU load (R2 20 Hz frames), ASR on {cpus.split()[0]} A78C"
        elif l.startswith("list 0") or re.match(r"list \d+ ", l):
            pass
        out.append(l)
    open(f"{W}/tabs/as/{v}.table", "w").write("\n".join(out) + "\n")
print("ok", ai)
