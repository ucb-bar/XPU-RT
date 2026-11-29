#!/usr/bin/env python3
"""PREDECLARE A7, step 1 + reference: one ModelBlaster example network -> ONNX (same weights), fp32 PyTorch
reference on the calibration input and 8 held-out inputs, and the ModelBlaster int8 build's outputs on the same
held-out inputs (its own bit-exact numpy golden simulator, with the activation ranges frozen to the ones the
deployed build was calibrated with).

  export_model.py <model> <outdir>        (cwd = ModelBlaster root; PYTHONPATH = $MB_ROOT/src:$MB_ROOT)

Writes <outdir>/<model>.fp32.onnx, <model>.data.npz (calib input, held-out inputs, fp32 refs, MB int8 outputs),
<model>.meta.json (opset, shapes, MB int8 rel-L2 / max abs per held-out input, reproduction check vs the staged IR).
Calibration input = the model's get_sample_input() (seed 1), exactly what the deployed build calibrated on
(NUM_CALIBRATION=1, run_model_k1.sh default). Held-out inputs = get_sample_input(seed=101..108).
"""
import importlib, inspect, json, os, shutil, sys, tempfile
import numpy as np
import torch

model_name, outdir = sys.argv[1], sys.argv[2]
os.makedirs(outdir, exist_ok=True)
MB = os.getcwd()
STAGE = f"{MB}/build/k3_stage/{model_name}/int8"
mod = importlib.import_module(f"modelblaster.models.{model_name}")
from modelblaster.pipeline import extract_graph as eg  # noqa: E402

torch.manual_seed(0)
net = mod.get_model().eval()
calib = mod.get_sample_input()
held = [mod.get_sample_input(seed=101 + i) for i in range(8)]
distinct = len({h.numpy().tobytes() for h in held}) == 8


def fwd(x):
    with torch.no_grad():
        y = net(x)
    if isinstance(y, (list, tuple)):
        y = torch.cat([t.reshape(-1) for t in y])
    return y.detach().numpy().astype(np.float32)


ref_calib = fwd(calib); refs = [fwd(h) for h in held]

# ---- ONNX export (TorchScript exporter, opset 17), same module instance = same weights
OPSET = 17
onnx_path = f"{outdir}/{model_name}.fp32.onnx"
with torch.no_grad():
    _y = net(calib)
n_out = len(_y) if isinstance(_y, (list, tuple)) else 1
torch.onnx.export(net, (calib,), onnx_path, opset_version=OPSET, input_names=["input"],
                  output_names=[f"output{i}" for i in range(n_out)],
                  dynamo=False, do_constant_folding=True)
import onnxruntime as ort  # noqa: E402
s = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
onnx_outs = [np.concatenate([o.reshape(-1) for o in s.run(None, {"input": h.numpy()})]) for h in held]


def err(y, r):
    y = np.asarray(y, np.float64).reshape(-1); r = np.asarray(r, np.float64).reshape(-1)
    return dict(rel_l2=float(np.linalg.norm(y - r) / max(np.linalg.norm(r), 1e-30)), max_abs=float(np.abs(y - r).max()),
                nan=bool(not np.isfinite(y).all()))


onnx_fp32_host = [err(o, r) for o, r in zip(onnx_outs, refs)]

# ---- ModelBlaster int8: capture the calibrated ranges, then replay the golden simulator on held-out inputs
orig = eg.extract_int8
captured = {}


class _Capture(dict):
    """range_overrides stand-in: truthy; its items() reads extract_int8's max_abs (the calibrated ranges) and
    returns them unchanged, so the update is a no-op."""
    def __bool__(self): return True
    def items(self):
        fr = inspect.currentframe().f_back
        while fr is not None and "max_abs" not in fr.f_locals: fr = fr.f_back
        captured.update(fr.f_locals["max_abs"])
        return list(fr.f_locals["max_abs"].items())


def run_extract(sample, overrides, out):
    def patched(*a, **k):
        k["range_overrides"] = overrides
        return orig(*a, **k)
    eg.extract_int8 = patched
    saved = mod.get_sample_input
    mod.get_sample_input = lambda seed=1: sample
    argv = sys.argv
    sys.argv = ["extract_graph", "--model", model_name, "--quant", "int8", "--out-dir", out, "--num-calibration", "1"]
    try:
        eg.main()
    finally:
        sys.argv = argv; mod.get_sample_input = saved; eg.extract_int8 = orig
    z = np.load(f"{out}/io.npz"); g = json.load(open(f"{out}/graph.json"))
    return z, g


tmp = tempfile.mkdtemp(prefix=f"a7_{model_name}_", dir=outdir)
z0, g0 = run_extract(calib, _Capture(), f"{tmp}/calib")
st = np.load(f"{STAGE}/io.npz")
repro = {k: bool(np.array_equal(z0[k], st[k])) for k in st.files if k in z0.files}
gs = json.load(open(f"{STAGE}/graph.json"))
repro["graph_ops_equal"] = json.dumps(g0["ops"], sort_keys=True) == json.dumps(gs["ops"], sort_keys=True)
ranges = dict(captured)
onames = g0["output"]["tensors"]
oscale_vec = np.concatenate([np.full(int(np.prod(g0["tensors"][t]["shape"])), float(g0["tensors"][t]["quant"]["scale"]))
                             for t in onames])
oscale = [float(g0["tensors"][t]["quant"]["scale"]) for t in onames]
in_name = g0["input"]["tensor"] if isinstance(g0.get("input"), dict) and g0["input"].get("tensor") else None

mb_calib = z0["output"].astype(np.float64) * oscale_vec
mb_outs = []
for i, h in enumerate(held):
    zi, gi = run_extract(h, dict(ranges), f"{tmp}/h{i}")
    same_scales = all(gi["tensors"][k].get("quant") == g0["tensors"][k].get("quant") for k in g0["tensors"])
    if not same_scales:
        raise SystemExit(f"held-out {i}: scales moved under range_overrides")
    mb_outs.append(zi["output"].astype(np.float64) * oscale_vec)
shutil.rmtree(tmp)

mb_err = [err(o, r) for o, r in zip(mb_outs, refs)]
np.savez(f"{outdir}/{model_name}.data.npz", calib=calib.numpy(), held=np.stack([h.numpy() for h in held]),
         ref_calib=ref_calib, refs=np.stack(refs), mb_int8=np.stack(mb_outs), mb_int8_calib=mb_calib)
meta = dict(model=model_name, opset=OPSET, exporter="torch.onnx.export(dynamo=False) torch " + torch.__version__,
            input_shape=list(calib.shape), n_outputs=n_out, output_numel=int(ref_calib.size), heldout_distinct=distinct,
            heldout="get_sample_input(seed=101..108)", calibration="get_sample_input() (seed 1), 1 sample",
            mb_int8_repro_vs_staged=repro, mb_int8_out_scale=oscale,
            mb_int8_calib_err=err(mb_calib, ref_calib),
            mb_int8_err=mb_err, mb_int8_rel_l2_mean=float(np.mean([e["rel_l2"] for e in mb_err])),
            mb_int8_rel_l2_max=float(np.max([e["rel_l2"] for e in mb_err])),
            onnx_fp32_host_err_max=max(e["rel_l2"] for e in onnx_fp32_host))
json.dump(meta, open(f"{outdir}/{model_name}.meta.json", "w"), indent=1)
print("A7EXPORT", json.dumps({k: meta[k] for k in ("model", "mb_int8_repro_vs_staged", "mb_int8_rel_l2_mean",
                                                    "mb_int8_rel_l2_max", "onnx_fp32_host_err_max", "heldout_distinct")}))
