#!/usr/bin/env python3
"""A7 legged: ONNX exports from the ModelBlaster PyTorch definitions the deployed k3ir builds were extracted from.
  export_legged.py dlm|vipl OUTDIR      (env: the source study's PYTHONPATH / model env)"""
import sys, json, numpy as np, torch
which, out = sys.argv[1], sys.argv[2]
if which == "dlm":
    from modelblaster.models import dlm_student as M
    net = M.get_model().eval(); x = M.get_sample_input()
    names = ["x", "temb", "cond"]
else:
    from modelblaster.models import viplanner as M
    net = M.get_model().eval(); x = M.get_sample_input()
    names = ["depth", "sem", "goal"]
x = tuple(x) if isinstance(x, (list, tuple)) else (x,)
with torch.no_grad():
    y = net(*x)
ys = y if isinstance(y, (list, tuple)) else (y,)
p = f"{out}/{which}.fp32.onnx"
torch.onnx.export(net, x, p, input_names=names[:len(x)], output_names=[f"out{i}" for i in range(len(ys))],
                  opset_version=17, do_constant_folding=True, dynamo=False)
import onnxruntime as ort
s = ort.InferenceSession(p, providers=["CPUExecutionProvider"])
o = s.run(None, {n: t.numpy() for n, t in zip(names, x)})
err = max(float(np.abs(a - b.numpy()).max()) for a, b in zip(o, ys))
json.dump(dict(model=which, inputs={n: list(t.shape) for n, t in zip(names, x)}, outputs=[list(t.shape) for t in ys],
               export_max_abs_err=err, torch=torch.__version__, opset=17), open(f"{out}/{which}.meta.json", "w"), indent=1)
print(which, "export err", err, [list(t.shape) for t in x], [list(t.shape) for t in ys])
