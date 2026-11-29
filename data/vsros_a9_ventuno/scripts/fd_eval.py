#!/usr/bin/env python3
"""A12 trained FastDepth (ckpt_epoch12, SKIPS=1, 224): NYU Depth V2 val (654 frames), RoSE fastdepth_int8 protocol
(experiments/fastdepth_int8/scripts/fd_common.py: per-image d1 / rel, eval band 0.5-10 m, predictions clamped).
  fd_eval.py prep               -> fd_eval/val_<k>.bin (8 chunks of fp32 NCHW records)
  fd_eval.py score NAME OUT...  -> score prediction files (fp32 [N,1,224,224] concatenated, chunk order) -> fd_eval/NAME.json
  fd_eval.py fp32               -> PyTorch fp32 of our get_model (checks the checkpoint load)
"""
import json, os, sys
import numpy as np
sys.path.insert(0, "/scratch/dima/rose-infra/RoSE/experiments/fastdepth_int8/scripts")
import fd_common as C
O = "/scratch2/dima/vsros_sweep/a9_ventuno/fd_eval"
rgb, gt, names = C.load_val()
K = 8
idx = np.array_split(np.arange(len(rgb)), K)
cmd = sys.argv[1]
if cmd == "prep":
    for k, ii in enumerate(idx):
        rgb[ii].astype(np.float32).tofile(f"{O}/val_{k}.bin")
    print(len(rgb), [len(i) for i in idx])
elif cmd == "score":
    name, files = sys.argv[2], sys.argv[3:]
    pred = np.concatenate([np.fromfile(f, np.float32) for f in files]).reshape(-1, 224, 224)
    assert len(pred) == len(gt), (pred.shape, gt.shape)
    ev = C.aggregate([C.per_image(pred[i], gt[i]) for i in range(len(gt))])
    print(C.fmt(ev, name))
    json.dump(dict(name=name, n=len(gt), metrics=ev, files=files), open(f"{O}/{name}.json", "w"), indent=1)
elif cmd == "fp32":
    import torch
    from modelblaster.models import fastdepth as fdm
    torch.manual_seed(0)
    net = fdm.get_model().eval()
    with torch.no_grad():
        p = np.concatenate([net(torch.from_numpy(rgb[s:s + 16])).numpy()[:, 0] for s in range(0, len(rgb), 16)])
    p.astype(np.float32).tofile(f"{O}/pred_fp32_torch.bin")
    ev = C.aggregate([C.per_image(p[i], gt[i]) for i in range(len(gt))])
    print(C.fmt(ev, "fp32 torch")); json.dump(dict(name="fp32_torch", n=len(gt), metrics=ev), open(f"{O}/fp32_torch.json", "w"), indent=1)
