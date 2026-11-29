"""PREDECLARE A21: labelled IDSIA held-out set (segments 011/012, every frame) for DroNet task metrics.
Label mapping (the checkpoint's training run, logs/dronet/2026-04-27_17-10-41/config.json + sims/training/dataset_idsia.py):
steering target = CAMERA_TO_SIGN[camera] * omega_max, lc -> -1.0, sc -> 0.0, rc -> +1.0 (omega_max 1.0); preprocessing
Resize((112,112)) + ToTensor (eval transform, no augmentation). No collision labels exist in IDSIA, and the checkpoint's
collision head (linear2) was never trained (train_dronet.py trains linear1 only), so collision accuracy / F1 are not
defined for this network.  -> a21/idsia_val112_x.npy [N,1,3,112,112] float32, idsia_val112_y.npy [N], idsia_val112.json"""
import glob, json, numpy as np
from PIL import Image
from torchvision import transforms
I = "/scratch2/dima/misc_sw/XPU-RT/datasets/idsia/extracted"; O = "/scratch2/dima/vsros_sweep/a7_riscv/a21"
SIGN = {"lc": -1.0, "sc": 0.0, "rc": 1.0}
fs = sorted((f, c) for s in ("011", "012") for c in ("lc", "sc", "rc") for f in glob.glob(f"{I}/{s}/videos/{c}/*.frames/*.jpg"))
t = transforms.Compose([transforms.Resize((112, 112)), transforms.ToTensor()])
X = np.lib.format.open_memmap(f"{O}/idsia_val112_x.npy", mode="w+", dtype=np.float32, shape=(len(fs), 1, 3, 112, 112))
bad = []
for i, (f, c) in enumerate(fs):
    try: X[i, 0] = t(Image.open(f).convert("RGB")).numpy()
    except Exception as e: bad.append(i); X[i] = 0
X.flush(); y = np.array([SIGN[c] for f, c in fs], np.float32); np.save(f"{O}/idsia_val112_y.npy", y)
json.dump(dict(n=len(fs), bad=bad, src=[f for f, c in fs], mapping=SIGN, omega_max=1.0), open(f"{O}/idsia_val112.json", "w"))
print(len(fs), "bad", len(bad), {c: int((y == s).sum()) for c, s in SIGN.items()})
