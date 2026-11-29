#!/usr/bin/env python3
"""PREDECLARE A9 (VENTUNO): one sweep network -> k3ir mixed int8 plans for the neon / htp / aocl kinds.

  a9_build.py <model> <bank.npz> <outdir>      (cwd = ModelBlaster root; PYTHONPATH = $MB/src:$MB)

Stages (each its own IR dir under <outdir>/<model>/):
  fp32     extract_graph --quant fp32, golden input = bank calib[0] (A8's golden anchor)
  low      runtime kinds: conv2d_dw -> conv2d_grouped (G = C); elu / relu6 -> ewise1 (opc 20 / 15);
           then f16_ir.lower_cnn (inference BN folded into the conv before it, chunk / cat / upsample lowering);
           a BN that does not follow a conv (DroNet's pre-activation blocks) -> ewise2 mul + ewise2 add with
           per-channel constants (broadcast strides), numerically the extractor's own BN rule (x * scale + shift)
  int8     int8_mixed, policy {"base": "linear", "alpha": 0, "conv_as_linear": true} (the ViPlanner policy:
           every ungrouped conv an im2col + int8 linear, dynamic per-row int8 activations, per-channel weights);
           calibration = the A8 bank (32 samples; with alpha 0 it does not change the int8 IR)
  mixed    f16_ir f16: int8 linears + binary16 storage elsewhere; fp32 islands from the A8 bank's ranges
  nhwc     nhwc_ir.py (conv outputs stay in [H*W, C] rows)
  plan     pack_ir.py of `nhwc` (and of `mixed`, `int8` as fallbacks) -> <outdir>/<model>/<stage>.{plan,wblob,cblob}
Also writes held.bin (the 8 held-out inputs, fp32, concatenated), calib0.bin, ref.npy (fp32 PyTorch outputs of the
held inputs, flattened per record) and build.json.
"""
import copy, importlib, json, os, subprocess, sys
from pathlib import Path

import numpy as np
import torch

model, bank_path, outroot = sys.argv[1:4]
MB = Path.cwd()
OUT = Path(outroot) / model
OUT.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(MB / "harness_k3ir"))
sys.path.insert(0, str(MB / "gpu_eval" / "harness"))
import f16_ir  # noqa: E402
from mbir import load_ir  # noqa: E402
from modelblaster.pipeline import int8_mixed as M  # noqa: E402

PY = sys.executable
bank = np.load(bank_path)
calib = [np.asarray(c, np.float32) for c in bank["calib"]]
held = [np.asarray(h, np.float32) for h in bank["held"]]
mod = importlib.import_module(f"modelblaster.models.{model}")
rep = {"model": model, "bank": bank_path}

# ---------------------------------------------------------------- fp32 reference outputs (A8 method)
torch.manual_seed(0)
net = mod.get_model().eval()


def fwd(x):
    with torch.no_grad():
        y = net(torch.from_numpy(x.copy()))
    if isinstance(y, (list, tuple)):
        y = torch.cat([t.reshape(-1) for t in y])
    return y.detach().numpy().astype(np.float64).reshape(-1)


np.save(OUT / "ref.npy", np.stack([fwd(h) for h in held]))
np.concatenate([h.reshape(-1) for h in held]).astype(np.float32).tofile(OUT / "held.bin")
calib[0].reshape(-1).astype(np.float32).tofile(OUT / "calib0.bin")

# ---------------------------------------------------------------- fp32 extract
fp32 = OUT / "fp32"
if not (fp32 / "graph.json").exists():
    mod.get_sample_input = lambda seed=1: torch.from_numpy(calib[0].copy())
    from modelblaster.pipeline import extract_graph as eg
    argv = sys.argv
    sys.argv = ["extract_graph", "--model", model, "--quant", "fp32", "--out-dir", str(fp32)]
    try:
        eg.main()
    finally:
        sys.argv = argv
ir = load_ir(str(fp32))
in_name = f16_ir.input_names(ir)[0]
cal_files = []
for i, c in enumerate(calib):
    p = OUT / "calib" / f"c{i:02d}.npz"
    p.parent.mkdir(exist_ok=True)
    np.savez(p, **{in_name: c})
    cal_files.append(str(p))

# ---------------------------------------------------------------- lowering to runtime kinds
g = copy.deepcopy(ir.graph)
W = dict(ir.weights)
for op in g["ops"]:
    k, sh = op["op"], op.get("shape", {})
    if k == "conv2d_dw":
        C = sh["C"]
        op["op"] = "conv2d_grouped"
        op["shape"] = {"N": sh.get("N", 1), "IC": C, "IH": sh["IH"], "IW": sh["IW"], "OC": C, "OH": sh["OH"],
                       "OW": sh["OW"], "KH": sh["KH"], "KW": sh["KW"], "SH": sh["SH"], "SW": sh["SW"],
                       "PH": sh["PH"], "PW": sh["PW"], "DH": 1, "DW": 1, "G": C}
    elif k == "elu":
        op.update(op="ewise1", opc=20, p0=float(op.get("alpha", 1.0)), p1=0.0)
    elif k == "relu6":
        op.update(op="ewise1", opc=15, p0=0.0, p1=6.0)
pre = OUT / "pre"
f16_ir._save(g, W, str(pre), np.load(fp32 / "io.npz")["input"], ir.golden_out)
low0 = OUT / "low0"
rep["lower_cnn"] = f16_ir.lower_cnn(str(pre), str(low0))

lir = load_ir(str(low0))
g = copy.deepcopy(lir.graph)
W = dict(lir.weights)
ops, nbn = [], 0
for op in g["ops"]:
    if op["op"] != "batchnorm2d":
        ops.append(op)
        continue
    sh = op["shape"]
    N, C, HW = sh.get("N", 1), sh["C"], sh["H"] * sh["W"]
    assert N == 1, op["name"]
    x, y = op["inputs"][0], op["outputs"][0]
    mid = f"{y}__bnmul"
    g["tensors"][mid] = {"shape": list(g["tensors"][y]["shape"]), "dtype": "f32", "quant": None}
    for nm, key, tgt in (("scale", op["weight"], None), ("shift", op["bias"], None)):
        t = f"{y}__bn{nm}"
        W[f"const.{t}"] = np.asarray(W[key], np.float32).reshape(-1)
        g["tensors"][t] = {"shape": [C], "dtype": "f32", "quant": None, "const": f"const.{t}"}
    d = {"d0": 1, "d1": 1, "d2": 1, "d3": 1, "d4": C, "d5": HW}
    sa = {f"sa{i}": 0 for i in range(4)} | {"sa4": HW, "sa5": 1}
    sb = {f"sb{i}": 0 for i in range(4)} | {"sb4": 1, "sb5": 0}
    ops.append({"name": f"{op['name']}__mul", "op": "ewise2", "opc": 2, "alpha": 1.0, "inputs": [x, f"{y}__bnscale"],
                "outputs": [mid], "shape": d | sa | sb})
    ops.append({"name": f"{op['name']}__add", "op": "ewise2", "opc": 0, "alpha": 1.0,
                "inputs": [mid, f"{y}__bnshift"], "outputs": [y], "shape": d | sa | sb})
    nbn += 1
g["ops"] = ops
lir2 = M.as_ir(g, W)
o = f16_ir.walk(lir2, dict(lir.input_tensors("cpu")))
yv = torch.cat([o[t].reshape(-1).float() for t in lir2.output_names()])
low = OUT / "low"
f16_ir._save(g, W, str(low), np.load(fp32 / "io.npz")["input"], yv.numpy())
rep["bn_as_ewise2"] = nbn
rep["low_vs_fp32_golden_max_abs"] = float((yv - torch.from_numpy(ir.golden_out.reshape(-1))).abs().max())

# ---------------------------------------------------------------- int8_mixed, mixed (fp16), nhwc
pol = {"base": "linear", "alpha": 0.0, "keep_fp32": [], "conv_as_linear": True}
i8 = OUT / "int8"
rep["int8"] = f16_ir.int8(str(low), str(i8), cal_files, pol)
mx = OUT / "mixed"
rep["mixed"] = f16_ir.build_f16(str(i8), str(mx), cal_files)
nh = OUT / "nhwc"
r = subprocess.run([PY, str(MB / "harness_k3ir" / "nhwc_ir.py"), str(mx), str(nh)], capture_output=True, text=True)
rep["nhwc"] = {"rc": r.returncode, "out": r.stdout[-800:], "err": r.stderr[-800:]}
for st in ("nhwc", "mixed", "int8"):
    if not (OUT / st / "graph.json").exists():
        continue
    r = subprocess.run([PY, str(MB / "harness_k3ir" / "pack_ir.py"), str(OUT / st), str(OUT / st)],
                       capture_output=True, text=True)
    rep[f"pack_{st}"] = {"rc": r.returncode, "out": r.stdout[-600:], "err": r.stderr[-600:]}
gi = json.load(open(OUT / "nhwc" / "graph.json")) if (OUT / "nhwc" / "graph.json").exists() else None
if gi:
    import collections
    rep["nhwc_op_kinds"] = dict(collections.Counter(op["op"] for op in gi["ops"]))
rep["in_bytes"] = int(held[0].size * 4)
(OUT / "build.json").write_text(json.dumps(rep, indent=1, default=str))
print("A9BUILD", model, json.dumps({k: rep.get(k) for k in ("bn_as_ewise2", "low_vs_fp32_golden_max_abs")}),
      {s: rep.get(f"pack_{s}", {}).get("rc") for s in ("nhwc", "mixed", "int8")})
