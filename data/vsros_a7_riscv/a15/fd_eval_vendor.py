"""A15 / A14: NYU Depth V2 val (654) d1 / rel at 224 of the vendor FastDepth builds (trained ckpt_epoch12, SKIPS=1),
RoSE fastdepth_int8 protocol (fd_common.per_image / aggregate, as firesim/scripts/fd_eval224.py), host ONNX Runtime CPU EP.
  fd_eval_vendor.py <onnx dir> <out.json> <variant> [...]"""
import json, os, sys
import numpy as np, torch, torch.nn.functional as F, onnxruntime as ort
sys.path.insert(0, "/scratch/dima/rose-infra/RoSE/experiments/fastdepth_int8/scripts")
import fd_common as C
D, OUT = sys.argv[1], sys.argv[2]
rgb, gt, names = C.load_val(None)
x = F.interpolate(torch.from_numpy(rgb), size=(224, 224), mode="bilinear", align_corners=False).numpy()
up = lambda p: F.interpolate(torch.from_numpy(p)[:, None], size=gt.shape[1:], mode="bilinear", align_corners=False)[:, 0].numpy()
res = {}
for v in sys.argv[3:]:
    so = ort.SessionOptions(); so.intra_op_num_threads = 8
    s = ort.InferenceSession(f"{D}/fastdepth.{v}.onnx", so, providers=["CPUExecutionProvider"])
    p = np.concatenate([s.run(None, {"input": x[i:i + 1]})[0].reshape(1, 224, 224) for i in range(len(x))])
    res[v] = C.aggregate([C.per_image(q, g) for q, g in zip(up(p), gt)]); print(C.fmt(res[v], v), flush=True)
res["n"] = len(rgb); json.dump(res, open(OUT, "w"), indent=1)
