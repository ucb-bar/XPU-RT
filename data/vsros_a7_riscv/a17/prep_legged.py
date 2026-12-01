"""A17 legged data: (1) DA-V2 (Metric-Outdoor-Small, 280x378) on NYU Depth V2 val 654 (raw h5 RGB, PIL bicubic resize to
378x280, ImageNet norm = models/da2_small.frames preprocessing), fp32 predicted depth refs (k3_eval da2o_S_280x378.onnx on
host, = PyTorch within 1.4e-6 rel-L2); (2) CLIPSeg (rd64-refined, 352, prompt 'a dirt path') on the first 16 frames of the
A17 IDSIA 200 val list, CLIPSegProcessor pixel_values, fp32 logits refs (k3_eval clipseg_img.onnx, = PyTorch 6e-7).
  -> a17/inputs/{da2_nyu654.npz (x [654,1,3,280,378] f16-free float32? see note), da2_nyu654_ref.npy, clip16.npz, clip16_ref.npy}"""
import glob, json, os, numpy as np
from PIL import Image
O = "/scratch2/dima/vsros_sweep/a7_riscv/a17/inputs"
import h5py
fs = sorted(glob.glob("/scratch2/dima/nyu_h5/val/*/*.h5"))
mean, std = np.array([0.485, 0.456, 0.406]), np.array([0.229, 0.224, 0.225])
X = []
for f in fs:
    rgb = np.array(h5py.File(f)["rgb"]).transpose(1, 2, 0)
    a = np.asarray(Image.fromarray(rgb).resize((378, 280), Image.BICUBIC), np.float32) / 255.0
    X.append(((a - mean) / std).transpose(2, 0, 1)[None].astype(np.float32))
X = np.stack(X); np.save(f"{O}/da2_nyu654_x.npy", X)
json.dump(fs, open(f"{O}/da2_nyu654.json", "w")); print("da2 x", X.shape)
