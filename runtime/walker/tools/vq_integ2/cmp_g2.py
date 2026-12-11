#!/usr/bin/env python3
"""vq-integ2 gate check: walker gmpc dumps (nodes (hn+1) x 12 | u0 12) vs gmpc_bench --out (nodes | rew | Ys | traj | rew_mean | u0)"""
import sys, numpy as np, os
D = sys.argv[1]
K = 6 * 12
rows = [("m2_gpu", "mpc@G", ["ref0", "ref3"]), ("m2_cpu", "mpc", ["ref0", "ref3"]), ("m3_gpu", "mpcr@G", ["ref0", "ref3"]),
        ("m3_cpu", "mpcr", ["ref0", "ref3"]), ("v4_gpu", "v4@G", ["ref0", "ref3"]), ("v4_cpu", "v4", ["ref0"]),
        ("n512_gpu", "n512@G", ["ref0"]), ("n1k_gpu", "n1k@G", ["ref0"]),
        ("v4_split", "v4@S", ["ref0", "refp"]), ("n512_split", "n512@S", ["ref0", "refp"]), ("n1k_split", "n1k@S", ["ref0", "refp"])]
ok = True
for t, m, refs in rows:
    w = np.fromfile(f"{D}/{t}.{m}.out", "<u4")
    for r in refs:
        b = np.fromfile(f"{D}/{t}.{r}", "<u4")
        eq = np.array_equal(w[:K], b[:K]) and np.array_equal(w[K:K + 12], b[-12:])
        ok &= eq
        print(f"{t:11s} {m:7s} vs bench {r}: {'BYTE-EQUAL' if eq else 'DIFF'} (nodes {int((w[:K] != b[:K]).sum())} / {K} differ, u0 {int((w[K:K+12] != b[-12:]).sum())} / 12)")
print("ALL BYTE-EQUAL" if ok else "SOME DIFFER")
