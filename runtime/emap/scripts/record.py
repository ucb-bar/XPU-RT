"""Record depth frames for the emap port: the controller's Go1 plant (loco_hybrid studies, LH_STUDY) is moved
kinematically along a course (trunk at standing height, small lateral / yaw wobble so the grid scrolls in x and y and
the camera rotates), the trunk depth camera renders at every 0.1 m at three image sizes from the same poses.
Frame file (little endian): 'EMF1', int32 W, H, nframes, float32 fovy_deg; per frame float32 base[3], cam_t[3],
cam_R[9] (row-major, camera -> world), fallback height, depth[H*W] (z-depth, m). Plus gt_<tag>.npz: ground-truth height
per frame on the four map configurations (for the accuracy check).
  python record.py --out DIR [--course stairs:0.7,rubble:0.7] [--sizes 106x60,212x120,424x240]
Run with the controller venv (mujoco + EGL)."""
import os
STUDY_ROOT = os.environ.get("XPURT_STUDY_ROOT", os.path.expanduser("~/xpurt_studies"))  # study work folders, outside the repo
import argparse, os, sys, struct, math
os.environ.setdefault("MUJOCO_GL", "egl")
sys.path.insert(0, os.environ.get("LH_STUDY", f"{STUDY_ROOT}/loco_hybrid/ctrl/rbtrain/studies/loco_hybrid"))
import numpy as np, mujoco
import terrain as T, plant as PL

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True); ap.add_argument("--course", default="stairs:0.7,rubble:0.7")
ap.add_argument("--sizes", default="106x60,212x120,424x240"); ap.add_argument("--step", type=float, default=0.1)
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
c = T.course([(k.split(":")[0], float(k.split(":")[1])) for k in a.course.split(",")], seed=0)
xs = np.arange(0.0, c["x_end"] - 0.5, a.step)
poses = []
for i, x in enumerate(xs):
    y = 0.12 * math.sin(0.7 * x); yaw = 0.15 * math.sin(0.9 * x + 0.3)
    z = max(float(T.height_at(c, x, y)), float(T.height_at(c, x + 0.2, y)), float(T.height_at(c, x - 0.2, y))) + 0.28
    poses.append((x, y, z, yaw, float(T.height_at(c, x, y))))
for sz in a.sizes.split(","):
    W, H = map(int, sz.split("x"))
    p = PL.Plant(c, obs_noise=False, cam_wh=(W, H))
    with open(f"{a.out}/frames_{sz}.bin", "wb") as f:
        f.write(b"EMF1" + struct.pack("<iiif", W, H, len(poses), 58.0))
        for (x, y, z, yaw, zg) in poses:
            p.d.qpos[:3] = [x, y, z]; p.d.qpos[3:7] = [math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)]
            mujoco.mj_forward(p.m, p.d)
            d = p.depth().astype(np.float32); cpos, cmat = p.cam_pose()
            hdr = np.concatenate([[x, y, z], cpos, cmat.ravel(), [zg]]).astype(np.float32)
            f.write(hdr.tobytes()); f.write(d.tobytes())
    print(sz, len(poses), "frames", flush=True)
np.savez(f"{a.out}/course.npz", h=c["h"], x0=c["x0"], y0=c["y0"], res=c["res"], poses=np.array(poses))
