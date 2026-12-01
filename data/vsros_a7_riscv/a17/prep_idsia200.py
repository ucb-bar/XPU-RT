"""PREDECLARE A17: 200 IDSIA val frames (segments 011/012, evenly spaced; first 8 = the A8 held-out frames, then 192
evenly spaced over the remaining val frames), per dronet rung size, A8 preprocessing (RGB Resize((s,s)) ToTensor [0,1]).
  -> a17/inputs/idsia200_<s>.npz (x [200,1,3,s,s] float32, src [200])"""
import glob, json, numpy as np
from PIL import Image
from torchvision import transforms
I = "/scratch2/dima/misc_sw/XPU-RT/datasets/idsia/extracted"; O = "/scratch2/dima/vsros_sweep/a7_riscv/a17/inputs"
va = sorted(f for s in (11, 12) for c in ("lc", "sc", "rc") for f in glob.glob(f"{I}/{s:03d}/videos/{c}/*.frames/*.jpg"))
spread = lambda lst, n: [lst[i] for i in np.linspace(0, len(lst) - 1, n).round().astype(int)]
h8 = spread(va, 8); rest = [f for f in va if f not in set(h8)]; src = h8 + spread(rest, 192)
a8 = np.load("/scratch2/dima/vsros_sweep/a8_recal/inputs/idsia_112.npz"); assert list(a8["held_src"]) == h8
for s in (48, 64, 80, 112, 128, 144):
    t = transforms.Compose([transforms.Resize((s, s)), transforms.ToTensor()])
    x = np.stack([t(Image.open(p).convert("RGB")).unsqueeze(0).numpy() for p in src]).astype(np.float32)
    np.savez(f"{O}/idsia200_{s}.npz", x=x, src=np.array(src)); print(s, x.shape, flush=True)
json.dump(dict(n=len(src), first8="A8 held-out", src=src, n_val_total=len(va)), open(f"{O}/idsia200.json", "w"), indent=1)
