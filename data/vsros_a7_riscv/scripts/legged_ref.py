#!/usr/bin/env python3
"""A7 legged task-level runners shared by the host check and the board bench (numpy + an ORT session per graph).
dlm: DDPM over windows exactly as k3ir ddpm_job (fp32 update order); vipl: per frame (depth, sem, goal);
svla: vision -> prefix -> 5 Euler flow steps as k3ir chunk_job."""
import numpy as np

def dlm_actions(run_step, win, sch, temb, steps=5, nc=360, n=192, ne=256):
    rec = nc + n + steps * n
    W = win.reshape(-1, rec); sch = sch.reshape(steps, 6); temb = temb.reshape(-1, ne)
    out = []
    for r in W:
        cond = r[:nc].reshape(1, 8, 45); x = r[nc:nc + n].copy()
        for s in range(steps):
            cc = sch[s]
            eps = run_step(x.reshape(1, 16, 12), temb[int(cc[0])][None], cond).reshape(-1)
            nz = r[nc + n + s * n: nc + n + (s + 1) * n]
            x0 = (x - np.float32(cc[1]) * eps) / np.float32(cc[2])
            x0 = np.clip(x0, -1.0, 1.0).astype(np.float32)
            m = np.float32(cc[3]) * x0 + np.float32(cc[4]) * x
            if cc[5] > 0: m = m + np.float32(cc[5]) * nz
            x = m.astype(np.float32)
        out.append(x.copy())
    return np.stack(out)
