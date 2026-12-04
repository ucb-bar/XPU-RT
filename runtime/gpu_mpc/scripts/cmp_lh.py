"""Compare one round-1 (GP_COSTV1) plan from this build's CPU backend with the controller's CPU copy
(loco_hybrid ctrl/third_party/gmpc/build/libgmpc_lh.so, gmpc_patch commit 047b6e1), same input and noise.
Usage: cmp_lh.py IN.bin (check_plan.py input, full model) [--lh LIB]"""
import os
STUDY_ROOT = os.environ.get("XPURT_STUDY_ROOT", os.path.expanduser("~/xpurt_studies"))  # study work folders, outside the repo
import argparse, ctypes, json, os
import numpy as np
import gmpc_py as G

ap = argparse.ArgumentParser(); ap.add_argument("inp")
ap.add_argument("--lh", default=f"{STUDY_ROOT}/loco_hybrid/ctrl/third_party/gmpc/build/libgmpc_lh.so")
ap.add_argument("--penmax", type=float, default=None); ap.add_argument("--slopemax", type=float, default=None)
a = ap.parse_args()
meta = json.load(open(a.inp + ".json")); inp = np.fromfile(a.inp, np.float32)
K = meta["hn"] + 1; p = 0
x0 = inp[:37].copy(); p = 37
nodes0 = inp[p:p + K * 12].copy(); p += K * 12
cx, cy, vx, wz, hd, t0 = inp[p:p + 6]; p += 6
seed = int(np.frombuffer(inp[p:p + 1].tobytes(), np.uint32)[0]); p += 1
patch = inp[p:p + 61 * 61].copy()
f = np.array([0.02, 0.05, 0.9, 0.5, 1.0, 0.04, 0.08, 0.28, float(meta.get("costv1", 0)), 1.0], np.float32)
P = lambda x: x.ctypes.data_as(ctypes.c_void_p)
out = {}
for name, path in (("ours", os.path.join(G.BUILD, "libgmpc_cpu.so")), ("controller", a.lh)):
    lib = ctypes.CDLL(path); lib.py_open2.restype = ctypes.c_void_p
    lib.py_open2.argtypes = None
    g = lib.py_open2(meta["N"], meta["H"], meta["hn"], meta["nd"], meta["nsub"], 61, 8, P(f))
    if name == "ours":
        for idx, v in ((65, a.penmax if a.penmax is not None else meta.get("penmax", 0)), (66, a.slopemax if a.slopemax is not None else meta.get("slopemax", 0))):
            lib.py_set_param(ctypes.c_void_p(g), ctypes.c_int(idx), ctypes.c_float(v))
    nodes = nodes0.copy(); u0 = np.zeros(12, np.float32); info = np.zeros(3, np.float32)
    args = [ctypes.c_void_p(g), P(x0), P(patch), ctypes.c_float(cx), ctypes.c_float(cy), ctypes.c_float(vx), ctypes.c_float(wz),
            ctypes.c_float(hd), ctypes.c_float(t0), ctypes.c_uint(seed), ctypes.c_int(meta["nd"]), P(nodes), P(u0)]
    if name == "ours": args.append(None)          # traj
    lib.py_plan(*args, P(info))
    lib.py_close(ctypes.c_void_p(g))
    out[name] = (nodes, info.copy())
dn = np.abs(out["ours"][0] - out["controller"][0]).max()
print(json.dumps(dict(nodes_maxabs=float(dn), nodes_step=float(np.abs(out["ours"][0] - nodes0).max()),
                      rew_mean=[float(out["ours"][1][0]), float(out["controller"][1][0])],
                      rew_nominal=[float(out["ours"][1][1]), float(out["controller"][1][1])])))
