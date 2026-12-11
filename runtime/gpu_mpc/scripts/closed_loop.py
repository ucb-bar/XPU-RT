"""Closed-loop sanity check of the gmpc full-order MPC (CPU backend via ctypes, host build) on the loco-hybrid Go1 plant
(plant.py: mjlab Go1, 200 Hz physics, elliptic cone, the course's hfield). Every 20 ms: robot-centric world-yaw-aligned
patch (terrain.patch), plan (DIAL: first plan Ndiffuse_init iterations), apply the first control as joint targets for one
tick (4 physics steps), shift the nodes by one tick. Reports forward speed, height, falls.
Usage: closed_loop.py [--course flat|rough:0.5|stairs:0.3] [--N 512] [--H 16] [--nd 2] [--nsub 2] [--secs 6] [--vx 0.5]"""
import argparse, ctypes, json, math, os, sys, time
import numpy as np
import gmpc_py as G

sys.path.insert(0, G.LOCO_STUDY)
import plant as PL
import terrain as T


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--course", default="flat"); ap.add_argument("--N", type=int, default=512); ap.add_argument("--H", type=int, default=16)
    ap.add_argument("--nd", type=int, default=2); ap.add_argument("--nd0", type=int, default=8); ap.add_argument("--nsub", type=int, default=2)
    ap.add_argument("--secs", type=float, default=6.0); ap.add_argument("--vx", type=float, default=0.5); ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--out", default=None)
    a = ap.parse_args()
    kind, _, d = a.course.partition(":")
    c = T.course([(kind, float(d or 0.0))] * (1 if kind != "flat" else 2), seed=a.seed)
    p = PL.Plant(c, obs_noise=False, render=False)
    lib = ctypes.CDLL(os.path.join(G.BUILD, "libgmpc_cpu.so"))
    lib.py_open.restype = ctypes.c_void_p
    for f in ("py_plan", "py_shift", "py_close"):
        getattr(lib, f).argtypes = None
    g = lib.py_open(1, 1, a.N, a.H, a.nd, a.nsub, a.threads)
    n, res = 61, 0.04
    K = 5
    nodes = np.tile(G.q2act(PL.DEFAULT_Q), (K, 1)).astype(np.float32)
    u0 = np.zeros(12, np.float32); info = np.zeros(3, np.float32)
    P = lambda x: x.ctypes.data_as(ctypes.c_void_p)
    log = dict(t=[], x=[], vx=[], z=[], wall=[], rew=[])
    fell = False
    steps = int(a.secs / 0.02)
    for k in range(steps):
        st = np.concatenate([p.d.qpos, p.d.qvel]).astype(np.float32)
        cx, cy = float(p.d.qpos[0]), float(p.d.qpos[1])
        patch = T.patch(c, cx, cy, n, res).astype(np.float32)
        lib.py_plan(ctypes.c_void_p(g), P(st), P(patch), ctypes.c_float(cx), ctypes.c_float(cy), ctypes.c_float(a.vx), ctypes.c_float(0.0),
                    ctypes.c_float(0.0), ctypes.c_float(p.t), ctypes.c_uint(1000 + k), ctypes.c_int(a.nd0 if k == 0 else a.nd),
                    P(nodes), P(u0), None, P(info))
        p.step_targets(u0.astype(np.float64), n=4)
        lib.py_shift(ctypes.c_void_p(g), P(nodes), ctypes.c_int(1))
        b = p.base()
        log["t"].append(p.t); log["x"].append(float(b["pos"][0])); log["vx"].append(float(b["vb"][0]))
        log["z"].append(float(b["pos"][2] - T.height_at(c, b["pos"][0], b["pos"][1]))); log["wall"].append(float(info[2])); log["rew"].append(float(info[0]))
        if p.fallen():
            fell = True
            break
    lib.py_close(ctypes.c_void_p(g))
    vx = np.array(log["vx"]); i0 = min(len(vx) // 3, 50)
    res_ = dict(course=a.course, N=a.N, H=a.H, nd=a.nd, nsub=a.nsub, vx_cmd=a.vx, secs=len(vx) * 0.02, fell=fell,
                x_final=log["x"][-1], vx_mean=float(vx[i0:].mean()), z_mean=float(np.mean(log["z"][i0:])), z_min=float(np.min(log["z"])),
                plan_ms_med=float(np.median(log["wall"][1:])))
    print(json.dumps(res_))
    if a.out:
        json.dump(dict(summary=res_, log=log), open(a.out, "w"))


if __name__ == "__main__":
    main()
