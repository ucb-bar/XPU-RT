#!/usr/bin/env python3
"""rel-L2 of run outputs (record 0 of the held set) vs the fp32 PyTorch reference, and vs the standalone backend output."""
import sys, os, numpy as np
A = "/scratch2/dima/vsros_sweep/a9_ventuno"
for p in sys.argv[1:]:
    n = os.path.basename(p).replace("dump.", "").replace(".out", "")
    net = n.split("@")[0]
    ref = np.load(f"{A}/builds/{net}/ref.npy")[0]
    y = np.fromfile(p, np.float32).astype(np.float64)
    if y.size != ref.size:
        print(p, "size", y.size, ref.size); continue
    st = np.fromfile(f"{A}/board_out/{net}.nhwc.b1.bin", np.float32)[:ref.size].astype(np.float64)
    print(f"{p}: rel_l2_vs_fp32={np.linalg.norm(y-ref)/np.linalg.norm(ref):.5f} max_abs_vs_standalone_neon={np.abs(y-st).max():.3g}")
