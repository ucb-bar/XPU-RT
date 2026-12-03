#!/usr/bin/env python3
"""whisper-npu gate / in-walker profile tables (12 epochs after 2 warm, each epoch one command: asrn unit 0 (mel) -> wenc
(NPU, whole plan or its op-range groups) -> asrn unit 1 (decode)), per CPU placement of the mel / decode, and the split-MPC
team-width gate (v4m3@S on the A78C x4 vs x3, same plan inputs: the dumps must be byte-identical).
  gen_gate.py [GROUPS.json] -> W/tabs/gate/{asr_<pl>.txt, mpc_b4.txt, mpc_b3.txt}, W/tabs/gate.models"""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import xw_table as xt  # noqa: E402
from common import W, NPU, WENC_UNITS, speech_lines  # noqa: E402

GRP = json.load(open(sys.argv[1]))["wenc"] if len(sys.argv) > 1 else [[0, WENC_UNITS]]
PL = {"a78x4": ([0, 1, 2, 3], [0, 1, 2, 3]), "a78x1": ([3], [3]), "a55x2": ([4, 5], [4, 5]), "a55x1": ([5], [5])}
os.makedirs(f"{W}/tabs/gate", exist_ok=True)


def asr_chain(path, mel, dec):
    ents, t = [], 0.0
    nodes = [("asr", "asr", 0.0, 0.0), ("wenc", "wenc@H", 0.0, 0.0)]
    ents.append(xt.Entry(id=0, node="asr", inst=0, group=0, job=0, u0=0, u1=1, start=t, dur=1.0, rem=1.0, rel=0.0, dl=1e4,
                         root=1, cpus=list(mel), preds=[]))
    for gi, (u0, u1) in enumerate(GRP):
        t += 1.0
        i = len(ents)
        ents.append(xt.Entry(id=i, node="wenc", inst=0, group=gi, job=1, u0=u0, u1=u1, start=t, dur=1.0, rem=1.0, rel=0.0,
                             dl=1e4, root=0, cpus=list(NPU), preds=[(i - 1, 0)]))
    i = len(ents)
    ents.append(xt.Entry(id=i, node="asr", inst=0, group=1, job=0, u0=1, u1=2, start=t + 1.0, dur=1.0, rem=1.0, rel=0.0,
                         dl=1e4, root=0, cpus=list(dec), preds=[(0, 0), (i - 1, 0)]))
    ents[0].preds = [(i, 1)]
    xt.write_table(path, 0.0, 12, 2, 0.0, nodes, 2, ents, comment=f"whisper-npu gate: mel {mel} -> wenc ({len(GRP)} groups) -> decode {dec}")


def mpc_chain(path, cpus):
    ents = [xt.Entry(id=0, node="mpc", inst=0, group=0, job=0, u0=0, u1=1, start=0.0, dur=1.0, rem=1.0, rel=0.0, dl=1e4,
                     root=1, cpus=list(cpus), preds=[(0, 1)])]
    xt.write_table(path, 0.0, 12, 2, 0.0, [("mpc", "v4m3@S", 0.0, 0.0)], 1, ents, comment=f"whisper-npu split-MPC team gate: {cpus}")


for k, (m, d) in PL.items():
    asr_chain(f"{W}/tabs/gate/asr_{k}.txt", m, d)
mpc_chain(f"{W}/tabs/gate/mpc_b4.txt", [0, 1, 2, 3])
mpc_chain(f"{W}/tabs/gate/mpc_b3.txt", [0, 1, 2])
L = ["# whisper-npu gate models: the NPU-encoder ASR (asrn + wenc) and the split MPC v4m3"] + speech_lines() + \
    ["model v4m3@S gmpc v4m3 1", "event asr wenc", "shed asr 3", "shed wenc 3"]
open(f"{W}/tabs/gate.models", "w").write("\n".join(L) + "\n")
for f in sorted(os.listdir(f"{W}/tabs/gate")):
    xt.read_table(f"{W}/tabs/gate/{f}")
print("ok", sorted(os.listdir(f"{W}/tabs/gate")), len(GRP), "wenc groups")
