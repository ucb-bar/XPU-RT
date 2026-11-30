"""Scene-agnostic YOLO person avoidance (A3 rule) and the true-state person oracle. Batched over envs (torch).

Held persons are world-frame (env-local) points, replaced wholesale at each YOLO job end; between
outputs they stay fixed in the world, so the drone's own motion is compensated (odometry).
"""
import math
import torch

PERSON_H = 1.75
CONF = 0.4
K = 8  # max held persons per env


class Held:
    def __init__(self, n, device):
        self.pts = torch.zeros(n, K, 2, device=device)
        self.ok = torch.zeros(n, K, dtype=torch.bool, device=device)
        self.pend_pts = torch.zeros_like(self.pts)
        self.pend_ok = torch.zeros_like(self.ok)

    def capture(self, mask, pts, ok):
        self.pend_pts[mask] = pts[mask]; self.pend_ok[mask] = ok[mask]

    def publish(self, mask):
        self.pts[mask] = self.pend_pts[mask]; self.ok[mask] = self.pend_ok[mask]


def world_from_body(p_xy, yaw, xb, yb):
    c, s = torch.cos(yaw)[:, None], torch.sin(yaw)[:, None]
    return torch.stack([p_xy[:, 0:1] + c * xb - s * yb, p_xy[:, 1:2] + s * xb + c * yb], -1)


def oracle_points(p_xy, yaw, people_xy, hfov=math.radians(60), rmax=20.0):
    """True person positions visible at capture (inside the horizontal FOV and range). people_xy (P,2)."""
    n, P = p_xy.shape[0], people_xy.shape[0]
    d = people_xy[None] - p_xy[:, None]                      # (n,P,2)
    c, s = torch.cos(yaw)[:, None], torch.sin(yaw)[:, None]
    xb = c * d[..., 0] + s * d[..., 1]; yb = -s * d[..., 0] + c * d[..., 1]
    vis = (xb > 0.3) & (xb < rmax) & (torch.atan2(yb.abs(), xb) < hfov / 2)
    pts = torch.zeros(n, K, 2, device=p_xy.device); ok = torch.zeros(n, K, dtype=torch.bool, device=p_xy.device)
    m = min(P, K)
    pts[:, :m] = people_xy[None, :m].expand(n, m, 2); ok[:, :m] = vis[:, :m]
    return pts, ok


def yolo_points(results, idx, p_xy, yaw, fx, cx, n, device, fy=None, cy=None, cam_h=1.01, mode="height", conf_th=None):
    """ultralytics results for envs `idx` -> world points (n,K,2), ok (n,K)."""
    pts = torch.zeros(n, K, 2, device=device); ok = torch.zeros(n, K, dtype=torch.bool, device=device)
    for j, r in zip(idx, results):
        b = r.boxes
        if b is None or len(b) == 0:
            continue
        cls = b.cls.view(-1); conf = b.conf.view(-1); xyxy = b.xyxy
        sel = (cls == 0) & (conf >= (CONF if conf_th is None else conf_th))
        xyxy = xyxy[sel][:K]
        if len(xyxy) == 0:
            continue
        h = (xyxy[:, 3] - xyxy[:, 1]).clamp_min(2.0)
        u = 0.5 * (xyxy[:, 0] + xyxy[:, 2])
        r_ = fx * PERSON_H / h                             # depth along the optical axis
        if mode in ("bottom", "min") and fy is not None:   # forest2: ground-plane range from the box bottom
            vb = xyxy[:, 3]
            rb = torch.where(vb > cy + 1.0, fy * cam_h / (vb - cy).clamp_min(1.0), torch.full_like(vb, 1e3))
            r_ = rb if mode == "bottom" else torch.minimum(r_, rb)
        xb = r_; yb = -r_ * (u - cx) / fx
        w = world_from_body(p_xy[j:j + 1], yaw[j:j + 1], xb[None].to(device), yb[None].to(device))[0]
        pts[j, :len(w)] = w; ok[j, :len(w)] = True
    return pts, ok


def lateral_cmd(held, p_xy, yaw, speed, lane=1.2, t_react=1.0, d0=2.0, vmax=1.5):
    """A6 rule: body lateral velocity to sidestep the nearest held person ahead in the path; also
    returns whether a person is inside the reaction distance (forward speed is capped then)."""
    d = held.pts - p_xy[:, None]
    c, s = torch.cos(yaw)[:, None], torch.sin(yaw)[:, None]
    xb = c * d[..., 0] + s * d[..., 1]; yb = -s * d[..., 0] + c * d[..., 1]
    D = t_react * speed + d0
    cand = held.ok & (xb > 0) & (xb < D) & (yb.abs() < lane)
    xm = torch.where(cand, xb, torch.full_like(xb, 1e9))
    k = xm.argmin(1)
    ar = torch.arange(len(k), device=xb.device)
    y = yb[ar, k]
    has = cand.any(1)
    sgn = torch.where(y >= 0, -torch.ones_like(y), torch.ones_like(y))
    v = sgn * torch.clamp(2.0 * (lane - y.abs()), min=0.0, max=vmax)
    return torch.where(has, v, torch.zeros_like(v)), has


# ---------------------------------------------------------------- A7 rule: tracked people (CV prediction)
class Tracks(Held):
    """Held people with constant-velocity tracks: each YOLO output is associated with the previous one
    (nearest neighbour within 1.5 m, world frame); velocity = displacement / capture-time difference."""

    def __init__(self, n, device):
        super().__init__(n, device)
        self.vel = torch.zeros_like(self.pts)
        self.tcap = torch.zeros(n, device=device); self.pend_t = torch.zeros(n, device=device)
        self.age = torch.zeros(n, K, device=device)
        self.gate_rel = 0.0                                   # forest2: gate = 1.5 m + gate_rel * range
        self.pend_org = torch.zeros(n, 2, device=device)

    def capture(self, mask, pts, ok, t, origin=None):
        super().capture(mask, pts, ok); self.pend_t[mask] = t
        if origin is not None:
            self.pend_org[mask] = origin[mask]

    def publish(self, mask):
        if not mask.any():
            return
        idx = torch.nonzero(mask).view(-1)
        newp, newok = self.pend_pts[idx], self.pend_ok[idx]
        oldp, oldok = self.pts[idx], self.ok[idx]
        dtc = (self.pend_t[idx] - self.tcap[idx]).clamp_min(1e-3)
        d = (newp[:, :, None] - oldp[:, None]).norm(dim=-1)              # (m,K,K)
        d = torch.where(oldok[:, None, :], d, torch.full_like(d, 1e9))
        dm, j = d.min(-1)
        gate = 1.5 + self.gate_rel * (newp - self.pend_org[idx][:, None]).norm(dim=-1)
        assoc = newok & (dm < gate) & (dtc[:, None] > 0.05)
        prev = torch.gather(oldp, 1, j[..., None].expand(-1, -1, 2))
        v = (newp - prev) / dtc[:, None, None]
        v = torch.where(assoc[..., None], v, torch.zeros_like(v)).clamp(-3, 3)
        if getattr(self, "vel_beta", 1.0) < 1.0:     # forest2: EMA of the associated track's velocity
            vold = torch.gather(self.vel[idx], 1, j[..., None].expand(-1, -1, 2))
            v = torch.where(assoc[..., None], self.vel_beta * v + (1 - self.vel_beta) * vold, v)
        self.vel[idx] = v
        oldage = torch.gather(self.age[idx], 1, j)
        self.age[idx] = torch.where(assoc, oldage + 1, torch.zeros_like(oldage))
        self.pts[idx] = newp; self.ok[idx] = newok; self.tcap[idx] = self.pend_t[idx]


def avoid_cmd_A7(tr, p_xy, yaw, speed, t, lane=1.2, horizon=2.0, d0=2.0, vmax=1.5, cross_v=0.3):
    """A7c: predict held people to now (constant velocity). A person in the lane (|y| < lane) is a threat
    when its closest point of approach (constant velocities, drone straight ahead at v) within `horizon` s
    is closer than `lane`, or it is in the lane closer than d0. Nearest threat: if its track is new
    (velocity unknown) or it moves across the path faster than cross_v -> yield (hover) until it leaves
    the lane; otherwise sidestep to `lane` m lateral separation, forward speed capped at max(1.5, 0.5 v).
    Returns (v_lat, forward-speed cap or -1)."""
    pp = tr.pts + tr.vel * (t - tr.tcap)[:, None, None]
    d = pp - p_xy[:, None]
    c, s = torch.cos(yaw)[:, None], torch.sin(yaw)[:, None]
    xb = c * d[..., 0] + s * d[..., 1]; yb = -s * d[..., 0] + c * d[..., 1]
    vxb = c * tr.vel[..., 0] + s * tr.vel[..., 1]; vyb = -s * tr.vel[..., 0] + c * tr.vel[..., 1]
    # closest point of approach within `horizon` s, relative to the drone flying straight at `speed`
    ux = vxb - speed; uy = vyb
    tstar = (-(xb * ux + yb * uy) / (ux * ux + uy * uy).clamp_min(1e-6)).clamp(0.0, horizon)
    dstar = torch.hypot(xb + ux * tstar, yb + uy * tstar)
    cand = tr.ok & (xb > -0.3) & (((dstar < lane) & (tstar < horizon)) | ((yb.abs() < lane) & (xb < d0)))
    xm = torch.where(cand, xb, torch.full_like(xb, 1e9)); k = xm.argmin(1)
    ar = torch.arange(len(k), device=xb.device)
    y, vy, age = yb[ar, k], vyb[ar, k], tr.age[ar, k]
    has = cand.any(1)
    yieldm = has & ((vy.abs() > cross_v) | (age < 1))
    sgn = torch.where(y >= 0, -torch.ones_like(y), torch.ones_like(y))
    vlat = sgn * torch.clamp(2.0 * (lane - y.abs()), min=0.0, max=vmax)
    vlat = torch.where(has & ~yieldm, vlat, torch.zeros_like(vlat))
    cap = torch.where(yieldm, torch.zeros_like(y), torch.where(has, torch.full_like(y, min(speed, max(1.5, 0.5 * speed))), -torch.ones_like(y)))
    return vlat, cap
