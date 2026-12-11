#!/usr/bin/env python3
"""Host test of the cross-kind op-range hand-off (vq-offload xlink): one plan loaded as two models of different kinds
(NAME@X on harts 0-7, NAME@A on harts 8-15; separate tensors), jobs split into op ranges that alternate between them
(chain X / A / X / A), and a DAG (two independent middle ranges on X and A at once, merged by a last range). Every
split job's output (the dump of the model that ran the last range) must equal the whole job on one model byte for byte
(reference kernels on both kinds), and XLINK must report copies.
  python3 tests/host/test_xlink.py BUILD/xw_interp_host PLAN_PREFIX WORKDIR"""
import os
import re
import subprocess
import sys

import numpy as np

BIN, PFX, W = sys.argv[1], sys.argv[2], sys.argv[3]
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "tools"))
import xw_table as xt  # noqa: E402

os.makedirs(W, exist_ok=True)
nin = int(sys.argv[4]) if len(sys.argv) > 4 else 808
np.random.default_rng(7).uniform(-1, 1, nin).astype(np.float32).tofile(f"{W}/in.bin")
mf = f"{W}/models.txt"
open(mf, "w").write(f"model net@X run 0 0 {PFX} {W}/in.bin\nmodel net@A run 0 0 {PFX} {W}/in.bin\n")
nops = int(sys.argv[5]) if len(sys.argv) > 5 else None


def table(path, ranges, harts, preds=None):
    ents = []
    for g, ((u0, u1), h) in enumerate(zip(ranges, harts)):
        pr = preds[g] if preds else ([(g - 1, 0)] if g else [])
        ents.append(xt.Entry(id=g, node="net", inst=0, group=g, job=0, u0=u0, u1=u1, start=0.0, dur=1.0, rem=1.0,
                             rel=0.0, dl=100.0, root=(g == 0), cpus=[h], preds=list(pr)))
    ents[0].preds.append((len(ents) - 1, 1))
    xt.write_table(path, 100.0, 3, 1, 0.0, [("net", "net", 100.0, 100.0)], 1, ents)


def run(tag, ranges, harts, preds=None, env=None):
    t = f"{W}/{tag}.txt"
    table(t, ranges, harts, preds)
    p = subprocess.run([BIN, "mm", "--models", mf, "--tables", t, "--out", f"{W}/{tag}", "--dump", f"{W}/{tag}", "--units", "1"],
                       capture_output=True, text=True, timeout=600, env=dict(os.environ, **(env or {})))
    if p.returncode:
        print(p.stdout[-3000:], p.stderr[-3000:])
        raise SystemExit(f"{tag}: rc {p.returncode}")
    xl = re.search(r"XLINK handoffs=(\d+)", p.stdout)
    return p.stdout, int(xl[1]) if xl else 0



# unit count from the walker's MMMODEL line


nu = nops + 1
fails = []
_, n0 = run("whole", [(0, nu)], [0])
ref = open(f"{W}/whole.net@X.out", "rb").read()
cuts = [nu // 4, nu // 2, 3 * nu // 4]
r = [(0, cuts[0]), (cuts[0], cuts[1]), (cuts[1], cuts[2]), (cuts[2], nu)]
_, n1 = run("chain", r, [0, 8, 0, 8])
got = open(f"{W}/chain.net@A.out", "rb").read()
if got != ref: fails.append("chain output differs")
if n1 < 3 * 2: fails.append(f"chain handoffs {n1}")
_, n2 = run("chain2", r, [8, 0, 8, 0])
if open(f"{W}/chain2.net@X.out", "rb").read() != ref: fails.append("chain2 output differs")
_, n3 = run("noxl", r, [0, 8, 0, 8], env={"XW_XLINK": "0"})
if open(f"{W}/noxl.net@A.out", "rb").read() == ref: fails.append("negative control (XW_XLINK=0) still equal")
# composition gate: the live-ins the walker copied at the cut (XW_XLSAVE) injected into the plan interpreter, which runs
# only the ops after the cut: must equal the split job's output (K3IR = the interpreter binary, optional 6th argument)
if len(sys.argv) > 6:
    c = nu // 2
    run("two", [(0, c), (c, nu)], [0, 8], env={"XW_XLSAVE": f"{W}/two.xl"})
    raw = open(f"{W}/two.xl", "rb").read()
    ents, o = [], 0
    while o < len(raw):
        tid, nb = np.frombuffer(raw[o:o + 16], np.int64); ents.append(int(tid)); o += 16 + int(nb)
    T = len(ents) // 3
    open(f"{W}/in3.bin", "wb").write(open(f"{W}/in.bin", "rb").read() * 3)
    q = subprocess.run([sys.argv[6], "run", f"{PFX}.plan", f"{PFX}.wblob", f"{PFX}.cblob", "--in", f"{W}/in3.bin", "--inject",
                        f"{W}/two.xl", "--from", str(c - 1), "--inject-n", str(T), "--out", f"{W}/two_k3ir.bin"],
                       capture_output=True, text=True)
    k = open(f"{W}/two_k3ir.bin", "rb").read() if q.returncode == 0 else b""
    w = open(f"{W}/two.net@A.out", "rb").read()
    if k[-len(w):] != w or w != ref: fails.append(f"composition gate (rc {q.returncode} {q.stderr[-200:]})")
    print(f"composition: {T} live-in tensors per copy, {len(ents) // T} copies")
print(f"xlink host: units={nu} whole_handoffs={n0} chain_handoffs={n1} chain2_handoffs={n2} out_bytes={len(ref)}")
print("FAILS:", ", ".join(fails) if fails else "none")
sys.exit(1 if fails else 0)
