"""A17: fp32 PyTorch reference [steer, collision] of a dronet rung on its idsia200 bank -> a17/inputs/ref_<m>.npy [200,2]
  ref_dronet.py <model> <size>   (cwd ModelBlaster vsros-k3 root, PYTHONPATH $MB/src:$MB)"""
import importlib, sys, numpy as np, torch
m, s = sys.argv[1], sys.argv[2]
mod = importlib.import_module(f"modelblaster.models.{m}"); torch.manual_seed(0); net = mod.get_model().eval()
x = np.load(f"/scratch2/dima/vsros_sweep/a7_riscv/a17/inputs/idsia200_{s}.npz")["x"]
with torch.no_grad():
    y = np.stack([torch.cat([t.reshape(-1) for t in net(torch.from_numpy(xi))]).numpy() for xi in x])
np.save(f"/scratch2/dima/vsros_sweep/a7_riscv/a17/inputs/ref_{m}.npy", y.astype(np.float32)); print(m, y.shape)
