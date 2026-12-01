#!/usr/bin/env python3
"""A17 board runner: one vendor build (vendor ORT, rt cpu | ep default) over an input set, outputs saved for host scoring.
  a17run.py <onnx> <cpu|ep> <in.npy> <out.npy> [--key x]      in.npy: [N, 1, ...] float32 (or .npz with --key)
Output: [N, total output elements] float32 (all graph outputs concatenated per sample). No affinity, ORT defaults."""
import sys, time
import numpy as np, onnxruntime as ort
onnx_p, rt, inp, outp = sys.argv[1:5]
key = sys.argv[sys.argv.index("--key") + 1] if "--key" in sys.argv else None
if rt == "ep":
    import spacemit_ort  # noqa: F401
so = ort.SessionOptions(); so.log_severity_level = 3
prov = (["CPUExecutionProvider"], [{}]) if rt == "cpu" else (["SpaceMITExecutionProvider", "CPUExecutionProvider"], [{}, {}])
s = ort.InferenceSession(onnx_p, so, providers=prov[0], provider_options=prov[1])
X = np.load(inp, mmap_mode="r") if key is None else np.load(inp)[key]
iname = s.get_inputs()[0].name
t0 = time.time(); Y = None
for i in range(len(X)):
    y = np.concatenate([o.reshape(-1) for o in s.run(None, {iname: np.ascontiguousarray(X[i], dtype=np.float32)})]).astype(np.float32)
    if Y is None: Y = np.lib.format.open_memmap(outp, mode="w+", dtype=np.float32, shape=(len(X), y.size))
    Y[i] = y
Y.flush(); print(f"A17RUN {onnx_p} {rt} n={len(X)} {time.time() - t0:.1f}s nan={int(not np.isfinite(np.asarray(Y)).all())}", flush=True)
