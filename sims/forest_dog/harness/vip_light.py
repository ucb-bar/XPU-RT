"""K1-native navigation planners (k1-lightrung, 2026-12-03): lighter drop-ins for ViPlanner in the forest_dog ViPlanner arms.

Arm key "planner" inside "vip" (default "vip" = the published ViPlanner, vip_model.VIP):
  "vip_lite"  the published ViPlanner weights with the semantic encoder on a smaller semantic image (arm key "shw", default
              [180, 320]; nearest resize of the ViPlanner colour image) and its 6 x 10 feature map repeated 2 x 2 (nearest)
              onto the decoder's 12 x 20 grid; the depth encoder and the decoder are unchanged. No retraining. The same graph
              is the K1 plan vipl_lite180 (ModelBlaster k1-lightrung models/viplanner_lite.py). EVAL-X3 (fp32): 1.7 cm mean
              plan change vs the full network on R2 inputs.
  "geoplan"   classic geometric local planner on the arm's metric depth (no network, no semantics): obstacle grid from the
              back-projected depth (points 0.2-1.6 m above the ground, 0.1 m cells, 8 x 8 m), exact distance transform,
              62 two-segment candidates (heading x first-leg length, then straight to the goal), cost = length + heading
              + clearance penalty, blocked candidates last; 5 keypoints along the cheapest; fear = 1 when every candidate is
              blocked. Same algorithm as k1_lightrung/code/geoplan.py and its C port lr_cpu.c (K1 1 hart: 1.1-4.0 ms,
              golden-identical keypoints). Keypoints go through the release's trajectory generator like ViPlanner's.
Both return (kp (n, 5, 3), path (n, 51, 3), fear (n, 1)) in the camera frame, as vip_model.VIP.plan.
"""
import math

import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import distance_transform_edt


class LiteVIP:
    def __init__(self, vip, shw=(180, 320)):
        self.v, self.shw = vip, tuple(int(x) for x in shw)
        self.ae = vip.net.ae

    @torch.no_grad()
    def plan(self, depth, sem, goal):
        d, s = self.v.prep(depth.to(self.v.dev), sem.to(self.v.dev))
        d = torch.where(torch.isfinite(d) & (d <= self.v.max_depth), d, torch.zeros_like(d))
        s = F.interpolate(s / 255.0, size=self.shw, mode="nearest")
        xd = self.ae.encoder_depth(d.expand(-1, 3, -1, -1))
        xs = self.ae.encoder_sem(s)
        if xs.shape[-2:] != xd.shape[-2:]:
            xs = F.interpolate(xs, size=xd.shape[-2:], mode="nearest")
        kp, fear = self.ae.decoder(torch.cat((xd, xs), dim=1), goal.to(self.v.dev).float())
        path = self.v.traj.TrajGeneratorFromPFreeRot(kp, step=0.1)
        return kp, path, fear


P = dict(stride=4, zmax=10.0, h_lo=0.20, h_hi=1.60, res=0.10, xmax=8.0, ymax=4.0, min_pts=2, c_hard=0.30, c_soft=0.60,
         w_clr=40.0, w_head=0.5, n_th=31, th_max=1.4, L1=(1.0, 2.0), smax=7.0, ds=0.10, gmax=7.0)


def _cands(goal, p):
    g = np.asarray(goal[:2], np.float64)
    gn = np.linalg.norm(g)
    if gn > p["gmax"]:
        g = g * p["gmax"] / gn
    out = []
    for th in np.linspace(-p["th_max"], p["th_max"], p["n_th"]):
        for L1 in p["L1"]:
            a = np.array([math.cos(th), math.sin(th)]) * L1
            seg2 = g - a
            l2 = np.linalg.norm(seg2)
            L = L1 + l2
            ss = np.arange(p["ds"], min(L, p["smax"]) + 1e-6, p["ds"])
            pts = np.where(ss[:, None] <= L1, ss[:, None] * a[None] / L1,
                           a[None] + (ss[:, None] - L1) * (seg2[None] / max(l2, 1e-6)))
            out.append((th, pts, L))
    return out


def geoplan(z, K, R, h, goal, hfov_deg, p=P):
    """one frame: z (H, W) metric z-depth numpy, K 3x3, R camera -> world, h camera height, goal (3,) camera frame."""
    H, W = z.shape
    s = p["stride"]
    v, u = np.mgrid[s // 2:H:s, s // 2:W:s].astype(np.float32)
    d = z[s // 2::s, s // 2::s].astype(np.float32)
    ok = np.isfinite(d) & (d > 0) & (d <= p["zmax"])
    x = d[ok]; y = -(u[ok] - K[0, 2]) / K[0, 0] * x; zc = -(v[ok] - K[1, 2]) / K[1, 1] * x
    hz = np.stack([x, y, zc], -1) @ np.asarray(R[2], np.float32) + h
    ob = (hz > p["h_lo"]) & (hz < p["h_hi"])
    nx, ny = int(round(p["xmax"] / p["res"])), int(round(2 * p["ymax"] / p["res"]))
    ix = np.floor(x[ob] / p["res"]).astype(int); iy = np.floor((y[ob] + p["ymax"]) / p["res"]).astype(int)
    k = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny)
    cnt = np.zeros((nx, ny), np.int32)
    np.add.at(cnt, (ix[k], iy[k]), 1)
    occ = cnt >= p["min_pts"]
    clr = (distance_transform_edt(~occ) * p["res"]).astype(np.float32) if occ.any() else np.full(occ.shape, 99.0, np.float32)
    thg = math.atan2(goal[1], goal[0])
    half = math.radians(hfov_deg / 2 - 2.0)
    best = None
    for th, pts, L in _cands(goal, p):
        ix = np.floor(pts[:, 0] / p["res"]).astype(int); iy = np.floor((pts[:, 1] + p["ymax"]) / p["res"]).astype(int)
        inside = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny) & (np.abs(np.arctan2(pts[:, 1], pts[:, 0])) <= half)
        c = np.full(len(pts), p["c_soft"], np.float32)
        c[inside] = clr[ix[inside], iy[inside]]
        blocked = bool((c < p["c_hard"]).any())
        dth = abs((th - thg + math.pi) % (2 * math.pi) - math.pi)
        J = L + p["w_head"] * dth + p["w_clr"] * float((np.maximum(0.0, p["c_soft"] - c) ** 2).sum()) + (1e3 if blocked else 0.0)
        if best is None or J < best[0]:
            best = (J, pts, blocked)
    _, pts, blocked = best
    m = len(pts)
    idx = [min(m - 1, int(round(m * f)) - 1) for f in (0.2, 0.4, 0.6, 0.8, 1.0)]
    kp = np.zeros((5, 3), np.float32)
    kp[:, :2] = pts[idx]
    return kp, float(blocked)


class GeoPlanner:
    def __init__(self, vip, hfov_deg=60.39):
        self.v, self.hfov = vip, float(hfov_deg)

    @torch.no_grad()
    def plan(self, z, K, Rs, hs, goal):
        """z (n, H, W) metric depth tensor; K 3x3 numpy; Rs (n, 3, 3) numpy; hs (n,) camera heights; goal (n, 3) tensor."""
        zn = z.float().cpu().numpy(); gn = goal.float().cpu().numpy()
        kps, fe = zip(*[geoplan(zn[j], K, Rs[j], float(hs[j]), gn[j], self.hfov) for j in range(len(zn))])
        kp = torch.as_tensor(np.stack(kps), device=self.v.dev)
        path = self.v.traj.TrajGeneratorFromPFreeRot(kp, step=0.1)
        return kp, path, torch.as_tensor(np.array(fe, np.float32)[:, None], device=self.v.dev)


class LRSeg:
    """k1-lightrung2: the fixed-class LR-ASPP MobileNetV3 segmenter (7 classes: ViPlanner's 6 + tall_grass, trained on sim
    frames, /scratch2/dima/k1_lightrung/seg) at input HxW (the K1 plan size), argmax -> ViPlanner class index (tall_grass ->
    terrain), nearest-upsampled to the camera size. rgb uint8 [B, H, W, 3] (device tensor) -> class index [B, H, W] (long)."""

    def __init__(self, dev, arch, ckpt, hw=(180, 320)):
        import os, sys
        sys.path.insert(0, os.environ.get("SEGNET_DIR", "/scratch2/dima/k1_lightrung/seg"))
        import seg_net as S
        self.m = S.SegNet(arch, pretrained=False).to(dev).eval()
        self.m.load_state_dict(torch.load(ckpt, map_location="cpu"))
        self.lut = torch.tensor(S.TO_VIP, device=dev); self.hw = tuple(hw)

    @torch.no_grad()
    def __call__(self, rgb):
        H, W = rgb.shape[1:3]
        x = F.interpolate(rgb.permute(0, 3, 1, 2).float() / 255.0, size=self.hw, mode="bilinear", align_corners=False)
        c = self.m(x).argmax(1)
        c = F.interpolate(c[:, None].float(), size=(H, W), mode="nearest")[:, 0].long()
        return self.lut[c].to(torch.uint8)      # uint8 like vip_rungs.ClipSegLR
