"""numpy reference of the release's TrajOpt.TrajGeneratorFromPFreeRot (viplanner/traj_cost_opt/traj_opt.py):
origin + 5 keypoints -> cubic Hermite spline (finite-difference tangents, uniform knots 0..5) sampled at step 0.1 -> 51 points.
"""
import numpy as np


def spline51(kp, step=0.1):
    """kp (5, 3) -> (51, 3)."""
    P = np.concatenate([np.zeros((1, 3)), np.asarray(kp, np.float64)], 0)
    n = len(P)
    x = np.arange(n, dtype=np.float64)
    xs = np.arange(0, n - 1 + step, step)
    m = (P[1:] - P[:-1]) / (x[1:] - x[:-1])[:, None]
    m = np.concatenate([m[:1], (m[1:] + m[:-1]) / 2, m[-1:]], 0)
    idx = np.searchsorted(x[1:], xs, side="left")
    idx = np.clip(idx, 0, n - 2)
    dx = x[idx + 1] - x[idx]
    t = (xs - x[idx]) / dx
    h00 = 1 - 3 * t ** 2 + 2 * t ** 3; h10 = t - 2 * t ** 2 + t ** 3; h01 = 3 * t ** 2 - 2 * t ** 3; h11 = -t ** 2 + t ** 3
    return (h00[:, None] * P[idx] + h10[:, None] * m[idx] * dx[:, None] + h01[:, None] * P[idx + 1]
            + h11[:, None] * m[idx + 1] * dx[:, None])
