#!/usr/bin/env python3
"""A7 legged: accuracy inputs / fp32 references (the sets our builds were judged on) + timing inputs, as .npy/.bin.
clip  1 frame (in15, the deployed input) vs the fp32 io.npz golden          (mb_k3_ports/work/clipseg)
da2   13 frames: in15 + frames 8..19 vs ref_fp32_8_19 (k3_fp16 img_acc)    (mb_k3_ports/work/da2)
vipl  frames 8..31 of forest_in.npz vs ref_kp / ref_fear (vipl_acc.py)      (k3_stacks/work/vipl)
dlm   64 held-out windows win_5 (deployed file) vs ref_5 (make_ddpm.py)      (mb_k3_ports/work/dlm)
svla  35 L6 observations (deployed obs_L6.bin order) vs the lerobot fp32 chunk refs (smolvla_gate results/i8/w/obs/L6)"""
import glob, json, os, sys
import numpy as np
O = sys.argv[1]; os.makedirs(O, exist_ok=True)
P = "/scratch2/dima/mb_k3_ports/work"
# clip
z = np.load(f"{P}/clipseg/in15.npz")
np.save(f"{O}/clip.acc_in.npy", z["pixel_values"].astype(np.float32))
np.save(f"{O}/clip.ref.npy", np.load(f"{P}/clipseg/fp32/io.npz")["output"].astype(np.float32).reshape(1, -1))
np.fromfile(f"{P}/clipseg/in15.bin", np.uint8).tofile(f"{O}/clip.mb_in.bin")          # pixel + cond (k3ir input)
# da2
fr = np.fromfile(f"{P}/da2/frames_8_19.bin", np.float32).reshape(12, 3, 280, 378)
x15 = np.load(f"{P}/da2/in15.npz")["img"].astype(np.float32)
acc = np.concatenate([x15, fr]); np.save(f"{O}/da2.acc_in.npy", acc); acc.tofile(f"{O}/da2.mb_in.bin")
r12 = np.fromfile(f"{P}/da2/ref_fp32_8_19.bin", np.float32).reshape(12, -1)
np.save(f"{O}/da2.ref.npy", np.concatenate([r12[7:8], r12]))
# vipl
z = np.load("/scratch2/dima/k3_stacks/work/vipl/forest_in.npz"); idx = list(range(8, 32))
np.savez(f"{O}/vipl.acc_in.npz", depth=z["depth"][idx], sem=z["sem"][idx], goal=z["goal"][idx])
np.savez(f"{O}/vipl.ref.npz", kp=z["ref_kp"][idx], fear=z["ref_fear"][idx])
with open(f"{O}/vipl.mb_in.bin", "wb") as f:
    for i in idx:
        f.write(np.concatenate([z["depth"][i].ravel(), z["sem"][i].ravel(), z["goal"][i].ravel()]).astype(np.float32).tobytes())
# dlm
D = f"{P}/dlm"
for n in ("win_5.bin", "sched_5.bin", "temb.bin", "ref_5.bin", "norm.json"):
    os.system(f"cp {D}/{n} {O}/dlm.{n}")
# svla
import torch
obs = sorted(glob.glob("/scratch2/dima/smolvla_gate/results/i8/w/obs/L6/*.pt"))
rec = {k: [] for k in ("pixels", "lang", "state", "noise", "ref")}
for f in obs:
    o = torch.load(f, weights_only=False)
    for k in rec: rec[k].append(o[k].float().numpy())
np.savez(f"{O}/svla.acc_in.npz", **{k: np.concatenate(v) for k, v in rec.items() if k != "ref"})
np.save(f"{O}/svla.ref.npy", np.concatenate(rec["ref"]))
json.dump([os.path.basename(f) for f in obs], open(f"{O}/svla.obs.json", "w"))
os.system(f"cp /scratch2/dima/smolvla_gate/runs_fs2/D2/ckpt_015000/stats.json {O}/svla.stats.json")
print("ok")
