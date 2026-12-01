#!/usr/bin/env python3
"""A15 / A14: trained FastDepth (ckpt_epoch12, SKIPS=1) at 224 -> ONNX (opset 17) + a7bench data (nyu_224 bank, refs).
  a15_fd.py <outdir>   (cwd ModelBlaster root, env MODELBLASTER_FASTDEPTH_CKPT / _SKIPS=1 / _INPUT=224)"""
import json, os, sys
import numpy as np, torch
O = sys.argv[1]
from modelblaster.models import fastdepth as M
net = M.get_model().eval()
b = np.load("/scratch2/dima/vsros_sweep/a14_fd224/inputs/nyu_224.npz")
x = torch.from_numpy(b["calib"][0].copy())
with torch.no_grad():
    refs = np.stack([net(torch.from_numpy(h.copy())).numpy().reshape(-1) for h in b["held"]])
torch.onnx.export(net, (x,), f"{O}/fastdepth.fp32.onnx", input_names=["input"], output_names=["output0"], opset_version=17,
                  do_constant_folding=True, dynamo=False)
import onnxruntime as ort
s = ort.InferenceSession(f"{O}/fastdepth.fp32.onnx", providers=["CPUExecutionProvider"])
e = max(float(np.abs(s.run(None, {"input": h})[0].reshape(-1) - r).max()) for h, r in zip(b["held"], refs))
np.savez(f"{O}/fastdepth.data.npz", calib=b["calib"][0], held=b["held"], refs=refs.astype(np.float32), calib32=b["calib"])
json.dump(dict(model="fastdepth (trained ckpt_epoch12, SKIPS=1, 224)", ckpt=os.environ.get("MODELBLASTER_FASTDEPTH_CKPT"),
               export_max_abs=e, ref_absmax=float(np.abs(refs).max())), open(f"{O}/fastdepth.meta.json", "w"), indent=1)
print("fastdepth export err", e, "ref max", float(np.abs(refs).max()))
