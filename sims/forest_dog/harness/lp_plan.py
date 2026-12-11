"""Local-planner evaluation (planner-eval): planner arms beside ViPlanner, plan post-processing and a pure-pursuit follower.

All planners take the same per-frame inputs the ViPlanner arms get (RGB 640x360, the arm's metric depth, its CLIPSeg class
image, the camera pose) and return a path in the trunk (body, yaw-aligned) frame: x forward, y left, metres, first point
near the robot. The harness turns it into the world frame like the ViPlanner path.

  XNavDP   X-NavDP (InternRobotics, CoRL 2026; code MIT, HF checkpoint licence unstated), Go2 embodiment (index 2).
           RGB history (8 frames from a 16-frame window, as the release's is_real setting) + metric depth 0.1-5 m + point
           goal -> 8 diffusion samples x 10 DDPM steps (24 cumulative waypoints) + critic. guide:
             "none"    no consistency guidance (plain DDPM, the critic picks the sample);
             "inpaint" gradient-free prefix inpainting: at the guided steps (k <= 5, as the release's guidance_step) the
                       predicted clean sample x0 is pulled to the previous plan (shifted into the current frame) with the
                       release's prefix weights and guidance factors, then the DDPM posterior mean is taken from it
                       (the release's RTC uses a VJP of x0 w.r.t. x_t instead; this drops the backward graph);
             "vjp"     the release's RTC guidance (predict_pointgoal_action_with_guidance), for reference.
           rerank (0/1): re-rank the 8 samples by critic z-score minus a CLIPSeg trail cost (ground projection of the
           first 3 m of each sample into the class image: off-trail 1, obstacle 5) instead of the critic alone.
  OmniEdge OmniVLA-edge (NHirose, MIT), 2-D pose goal (modality 4), 6 frames 96x96 spaced 0.3 s (3 Hz model tick),
           8 waypoints in 0.1 m units (typically 0.2-1 m long: the release's controller reads waypoint 4 as a heading),
           extended straight along the last segment to 3.5 m (extend()) for the follower.
  MBRA     MBRA point-goal (NHirose, MIT; UCLA-VAIL zoo ONNX), 6 frames 96x96 at 5 Hz, 8 waypoints x 0.8 m units.

Post-processing (Post):
  smooth tau  world-frame exponential blend of delivered plans by arc length: p = p_prev + a (p_new - p_prev),
              a = dt / (tau + dt) (the weave study's "sm" generalised from a straight lane to curved trails);
  spline      least-squares cubic B-spline (scipy splprep, s = 0.02 per point) of the blended path;
  mppi        MPPI refinement (unicycle, nominal speed, 3 s horizon at 0.1 s, 512 samples, warm start from the previous
              solution) on a body-frame grid from the class image projected to the ground (inverse perspective, flat
              ground at the camera height): trail 0, off-trail ground 1, obstacle / person / static 20, unseen 0.4;
              plus a soft prior to the input path and a goal-progress term.
Follower PurePursuit = the weave-diag RECOMMENDED_FOLLOWER.md spec (2026-12-03): L = clip(1.5 s * v_max, 1.5, 3.0) m,
target = the farthest plan point within L of the base, w = 2 max(v, 0.3) sin(alpha) / L, |w| <= 0.785 rad/s,
|dw/dt| <= 2 rad/s^2; forward speed as the CMU follower (ramp 1.25 m/s^2, turn in place above 0.7 rad, slow-down at the
path end), then the safety gate.
"""
import math
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
LP_VENDOR = os.environ.get("LP_VENDOR", os.path.join(os.path.dirname(HERE), "lp_vendor"))
LP_WEIGHTS = os.environ.get("LP_WEIGHTS", "/scratch2/dima/planner_eval/weights")
SEM_TRAIL, SEM_TERRAIN = 0, 1          # vip_sem.NAMES order: sidewalk, terrain, vegetation, person, sky, static
SEM_COST = np.array([0.0, 1.0, 20.0, 20.0, 0.4, 20.0], np.float32)


# ------------------------------------------------------------------------------------------------ geometry helpers
def yaw_of(q):
    w, x, y, z = q
    return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def tilt_R(q):
    """rotation trunk -> yaw-aligned frame (roll and pitch only), from quaternion wxyz."""
    w, x, y, z = q
    R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                  [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                  [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])
    yw = math.atan2(R[1, 0], R[0, 0]); c, s = math.cos(yw), math.sin(yw)
    Rz = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])
    return Rz.T @ R


def body_to_world(P, pos, yaw):
    c, s = math.cos(yaw), math.sin(yaw)
    out = np.zeros((len(P), 3))
    out[:, 0] = pos[0] + c * P[:, 0] - s * P[:, 1]
    out[:, 1] = pos[1] + s * P[:, 0] + c * P[:, 1]
    out[:, 2] = pos[2] if len(pos) > 2 else 0.0
    return out


def world_to_body(P, pos, yaw):
    c, s = math.cos(yaw), math.sin(yaw)
    d = np.asarray(P, np.float64)[:, :2] - np.asarray(pos, np.float64)[None, :2]
    return np.stack([c * d[:, 0] + s * d[:, 1], -s * d[:, 0] + c * d[:, 1]], 1)


def arc_resample(P, step=0.1, length=None):
    """polyline (n, >=2) -> points every `step` m of arc length (2-D)."""
    P = np.asarray(P, np.float64)[:, :2]
    if len(P) < 2:
        return P.copy()
    s = np.r_[0, np.cumsum(np.hypot(*np.diff(P, axis=0).T))]
    L = s[-1] if length is None else min(s[-1], length)
    ss = np.arange(0, L + 1e-9, step)
    return np.stack([np.interp(ss, s, P[:, 0]), np.interp(ss, s, P[:, 1])], 1)


def point_at_arc(P, d):
    P = np.asarray(P, np.float64)[:, :2]
    s = np.r_[0, np.cumsum(np.hypot(*np.diff(P, axis=0).T))]
    d = min(d, s[-1])
    return np.array([np.interp(d, s, P[:, 0]), np.interp(d, s, P[:, 1])])


def extend(P, to=3.5, step=0.1):
    """short paths (OmniVLA-edge: 8 waypoints, ~0.2-1 m) extended straight along their last segment to `to` m from the
    robot, so the follower's look-ahead and its end-of-path slow-down see a direction, not a stop point."""
    P = np.asarray(P, np.float64)
    if len(P) < 2 or np.hypot(*P[-1]) >= to:
        return P
    d = P[-1] - P[-2]
    if np.linalg.norm(d) < 1e-6:
        d = P[-1] - P[0]
    if np.linalg.norm(d) < 1e-6:
        d = np.array([1.0, 0.0])
    d = d / np.linalg.norm(d)
    k = int(np.ceil((to - np.hypot(*P[-1])) / step)) + 1
    return np.concatenate([P, P[-1] + np.arange(1, k + 1)[:, None] * step * d], 0)


class Ground:
    """inverse perspective: body-frame ground points <-> pixels for the level trunk camera (camera world-convention frame
    = trunk frame: x forward, y left, z up), flat ground h below the camera."""

    def __init__(self, K, H=360, W=640, cam_off=(0.25, 0.0, 0.05)):
        self.fx, self.fy, self.cx, self.cy = float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])
        self.H, self.W = H, W
        self.off = np.asarray(cam_off, np.float64)

    def pix(self, xy_body, h, Rt=np.eye(3)):
        """(n, 2) body-frame ground points (relative to the trunk origin) -> (u, v, valid)."""
        p = np.zeros((len(xy_body), 3))
        p[:, 0] = xy_body[:, 0] - self.off[0]; p[:, 1] = xy_body[:, 1] - self.off[1]; p[:, 2] = -h
        pc = p @ Rt          # yaw-aligned -> trunk (camera) frame: Rt^T p (row form)
        x = np.maximum(pc[:, 0], 1e-3)
        u = self.cx - self.fx * pc[:, 1] / x
        v = self.cy - self.fy * pc[:, 2] / x
        ok = (pc[:, 0] > 0.2) & (u >= 0) & (u < self.W) & (v >= 0) & (v < self.H)
        return u, v, ok

    def lookup(self, cls, xy_body, h, Rt=np.eye(3), unseen=-1):
        u, v, ok = self.pix(xy_body, h, Rt)
        out = np.full(len(xy_body), unseen, np.int64)
        out[ok] = cls[np.clip(v[ok].astype(int), 0, self.H - 1), np.clip(u[ok].astype(int), 0, self.W - 1)]
        return out


# ------------------------------------------------------------------------------------------------ X-NavDP
class XNavDP:
    def __init__(self, ckpt=None, device="cuda:0", embodiment=2, samples=8, guidance_step=5, hist=16, mem=8):
        sys.path.insert(0, os.path.join(LP_VENDOR, "xnavdp", "eval", "src"))
        sys.path.insert(0, os.path.join(LP_VENDOR, "xnavdp", "third_party"))
        from policy_network_embodiment import NavDP_Policy_Embodiment, get_prefix_weights
        self.get_prefix_weights = get_prefix_weights
        ckpt = ckpt or os.path.join(LP_WEIGHTS, "xnavdp", "x-navdp_posttrain.ckpt")
        self.net = NavDP_Policy_Embodiment(224, mem, 24, 16, 8, 384, device=device)
        sd = torch.load(ckpt, map_location=device)
        missing, unexpected = self.net.load_state_dict(sd, strict=False)
        self.load_info = dict(missing=len(missing), unexpected=len(unexpected), ckpt=os.path.basename(ckpt))
        self.net.to(device).eval()
        self.dev, self.emb, self.S, self.gstep, self.hist, self.mem = device, embodiment, samples, guidance_step, hist, mem
        self.state = {}
        self.params = sum(p.numel() for p in self.net.parameters())
        self.wts = self.net.weight

    # pre-processing as the release's NavDP_Agent.process_image / process_depth (pad to square, 224)
    @staticmethod
    def _sq(img, size=224, depth=False):
        import cv2
        H, W = img.shape[:2]; prop = size / max(H, W)
        r = cv2.resize(img, (-1, -1), fx=prop, fy=prop, interpolation=cv2.INTER_LINEAR if not depth else cv2.INTER_NEAREST)
        ph, pw = max((size - r.shape[0]) // 2, 0), max((size - r.shape[1]) // 2, 0)
        r = np.pad(r, ((ph, ph), (pw, pw)) + (((0, 0),) if r.ndim == 3 else ()), mode="constant")
        return cv2.resize(r, (size, size), interpolation=cv2.INTER_LINEAR if not depth else cv2.INTER_NEAREST)

    def reset(self, i):
        self.state.pop(i, None)

    def _push(self, i, rgb_u8):
        im = self._sq(rgb_u8).astype(np.float32) / 255.0
        st = self.state.setdefault(i, dict(q=np.zeros((self.hist, 224, 224, 3), np.float32), n=0, last=None))
        idx = np.linspace(0, self.hist - 1, self.mem - 1).astype(np.int64)
        frames = np.concatenate([st["q"][idx], im[None]], 0)
        st["q"][:-1] = st["q"][1:]; st["q"][-1] = im; st["n"] += 1
        return frames

    def _prev_prefix(self, i, pos, yaw):
        """previous plan (body frame at its plan time) -> current body frame, from the point nearest the robot on,
        as velocity actions (x4) padded to 24; valid length (0 = no guidance)."""
        st = self.state.get(i)
        if st is None or st["last"] is None:
            return np.zeros((24, 3), np.float32), 0
        Pw = st["last"]
        Pb = world_to_body(Pw, pos, yaw)
        Pb = np.concatenate([np.zeros((0, 2)), Pb], 0)
        d = np.hypot(Pb[:, 0], Pb[:, 1]); j = int(np.argmin(d))
        seg = Pb[j + 1:]
        if len(seg) < 2:
            return np.zeros((24, 3), np.float32), 0
        seg = np.concatenate([np.zeros((1, 2)), seg], 0)
        vel = (seg[1:] - seg[:-1]) * 4.0
        out = np.zeros((24, 3), np.float32); n = min(24, len(vel)); out[:n, :2] = vel[:n]
        return out, n

    @torch.no_grad()
    def _encode(self, frames, depth, goal):
        net = self.net
        rgbd = net.rgbd_encoder(frames, depth)
        ge = net.point_encoder(torch.as_tensor(goal, dtype=torch.float32, device=self.dev)).unsqueeze(1)
        return rgbd, ge

    def plan(self, envs, rgb, depth, goals, poses, guide="inpaint", sem=None, ground=None, hcam=None, tilts=None, rerank=0):
        """envs list; rgb (n,H,W,3) uint8; depth (n,H,W) metres; goals (n,3) body frame; poses [(pos(3), yaw)].
        -> list of (path_body (25,2) incl. origin, info dict)."""
        n = len(envs); net = self.net; S = self.S
        frames = np.stack([self._push(i, rgb[j]) for j, i in enumerate(envs)])                     # (n, 8, 224, 224, 3)
        dep = np.stack([self._sq(np.nan_to_num(depth[j].astype(np.float32), posinf=0.0), depth=True) for j in range(n)])
        dep[(dep > 5.0) | (dep < 0.1)] = 0.0
        dep = dep[..., None]
        g = np.asarray(goals, np.float32).copy(); nr = np.linalg.norm(g, axis=1, keepdims=True)
        g = np.where(nr > 25.0, g * 25.0 / np.maximum(nr, 1e-6), g)
        prev = [self._prev_prefix(i, poses[j][0], poses[j][1]) for j, i in enumerate(envs)]
        if guide == "vjp":
            gf = np.tile(np.array([0.5] * 6 + [0.05] * 2, np.float32), (n, 1))
            for j in range(n):
                if prev[j][1] == 0: gf[j] = 0
            all_t, vals, _, _ = net.predict_pointgoal_action_with_guidance(
                g, frames, dep, sample_num=S, valid_segment_len=np.array([p[1] for p in prev]),
                prev_action=np.stack([p[0] for p in prev]), start_index=0, end_index=23, guidance_factor=gf,
                guidance_step=self.gstep, prefix_attention_schedule="exp", embodiment=self.emb)
        else:
            all_t, vals = self._sample(g, frames, dep, prev, guide)
        out = []
        for j, i in enumerate(envs):
            v = vals[j].astype(np.float64); score = (v - v.mean()) / (v.std() + 1e-6)
            tc = np.zeros(S)
            if rerank and sem is not None:
                for s_ in range(S):
                    P = arc_resample(np.concatenate([np.zeros((1, 2)), all_t[j, s_, :, :2]], 0), 0.1, 3.0)
                    c = ground.lookup(sem[j], P, hcam[j], tilts[j])
                    tc[s_] = float(np.mean(np.where(c < 0, 0.4, SEM_COST[np.clip(c, 0, 5)].clip(0, 5))))
                score = score - 2.0 * tc
            b = int(np.argmax(score))
            P = np.concatenate([np.zeros((1, 2)), all_t[j, b, :, :2]], 0)
            self.state[i]["last"] = body_to_world(P, poses[j][0], poses[j][1])[:, :2]
            out.append((P, dict(best=b, q=[round(float(x), 3) for x in v], tc=[round(float(x), 3) for x in tc],
                                guided=int(prev[j][1] > 0 and guide != "none"))))
        return out

    @torch.no_grad()
    def _sample(self, g, frames, dep, prev, guide):
        net, S, dev = self.net, self.S, self.dev
        n = len(g)
        rgbd, ge = self._encode(frames, dep, g)
        rgbd = torch.repeat_interleave(rgbd, S, 0); ge = torch.repeat_interleave(ge, S, 0)
        pa = torch.as_tensor(np.stack([p[0] for p in prev]), device=dev).repeat_interleave(S, 0)
        vl = torch.as_tensor(np.array([p[1] for p in prev]), device=dev).repeat_interleave(S, 0)
        gm = torch.as_tensor(np.array([0.5] * 6 + [0.05] * 2, np.float32), device=dev).repeat(n).view(-1, 1, 1)
        gm = gm * (vl > 0).float().view(-1, 1, 1)
        sch = net.noise_scheduler
        x = torch.randn((S * n, 24, 3), device=dev)
        for k in sch.timesteps[:]:
            eps = net.predict_noise(x, k.unsqueeze(0), ge, rgbd) if k >= net.ft_step else net.predict_noise_ft(x, k.unsqueeze(0), ge, rgbd, self.emb)
            if guide == "inpaint" and k <= self.gstep:
                prev_t = sch.previous_timestep(k)
                a_t = sch.alphas_cumprod[k]; a_p = sch.alphas_cumprod[prev_t] if prev_t >= 0 else sch.one
                b_t, b_p = 1 - a_t, 1 - a_p; ca = a_t / a_p; cb = 1 - ca
                x0 = sch.step(model_output=eps, timestep=k, sample=x).pred_original_sample
                w = self.get_prefix_weights(start=0, end=vl, total=24, schedule="exp", device=dev)
                x0 = x0 + gm * w * (pa - x0)
                mu = (a_p ** 0.5 * cb / b_t) * x0 + (ca ** 0.5 * b_p / b_t) * x
                var = torch.clamp((1 - a_p) / (1 - a_t) * cb, min=1e-20)
                x = mu + var ** 0.5 * torch.randn_like(x) if prev_t >= 0 else mu
            else:
                x = sch.step(model_output=eps, timestep=k, sample=x).prev_sample
        fa = net.smooth_trajectory(x, num_points=25, smooth_factor=0.5, weight=self.wts)
        pq = net.smooth_cumulative_trajectory(torch.cumsum(x / 4.0, 1), num_points=25, smooth_factor=0.5, weight=self.wts)
        q1, q2 = net.predict_pointgoal_q(pq, rgbd, ge, is_target=False, embodiment=self.emb)
        vals = ((q1 + q2) / 2).reshape(n, S).cpu().numpy()
        traj = torch.cumsum(fa / 4.0, 1).reshape(n, S, 24, 3).cpu().numpy()
        return traj, vals


class XNavDPSplit(XNavDP):
    """X-NavDP as the board runs it (planner-port graphs, vendor/xnavdp/xnav_split.py = ModelBlaster models/xnavdp.py,
    fp32, equal to the release to rel-L2 <= 4e-6 per graph): RGB ViT once per new frame with a ring of 16 token sets
    (the release's 8-of-16 frame selection), depth ViT, fusion once per plan, 10 denoiser steps with the memory shared
    by the 8 samples (step_base t >= 6, step_ft t < 6), critic. Same guidance / re-ranking / outputs as XNavDP."""

    def __init__(self, device="cuda:0", **kw):
        super().__init__(device=device, **kw)
        os.environ["XNAV_CKPT"] = os.path.join(LP_WEIGHTS, "xnavdp", "x-navdp_posttrain.ckpt")
        os.environ.setdefault("XNAV_EMB", str(self.emb))
        sys.path.insert(0, os.path.join(LP_VENDOR, "xnavdp"))
        import xnav_split as XS
        self.XS = XS
        self.g = {p: XS.build(p, self.S).to(device) for p in ("rgb", "dep", "fuse", "step_base", "step_ft", "critic")}
        self.ring = {}
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
        half = 192; e = torch.exp(torch.arange(half, device=device) * -(math.log(10000) / (half - 1)))
        self.temb = {int(k): torch.cat(((float(k) * e).sin(), (float(k) * e).cos()))[None] for k in self.net.noise_scheduler.timesteps}
        with torch.no_grad():
            self.tok0 = self._rgb_tok(np.zeros((224, 224, 3), np.float32))

    def reset(self, i):
        self.state.pop(i, None); self.ring.pop(i, None)

    @torch.no_grad()
    def _rgb_tok(self, im01):
        x = torch.as_tensor(im01, device=self.dev).permute(2, 0, 1)[None]
        return self.g["rgb"]((x - self.mean) / self.std)

    @torch.no_grad()
    def _cond(self, i, rgb_u8, depth_m, goal):
        im = self._sq(rgb_u8).astype(np.float32) / 255.0
        r = self.ring.setdefault(i, [self.tok0] * self.hist)
        idx = np.linspace(0, self.hist - 1, self.mem - 1).astype(np.int64)
        toks = [r[j] for j in idx]
        cur = self._rgb_tok(im)
        r.pop(0); r.append(cur)
        st = self.state.setdefault(i, dict(last=None, n=0)); st["n"] += 1
        d = self._sq(np.nan_to_num(depth_m.astype(np.float32), posinf=0.0), depth=True)
        d[(d > 5.0) | (d < 0.1)] = 0.0
        td = self.g["dep"](torch.as_tensor(d, device=self.dev)[None, None])
        tokens = torch.cat(toks + [cur, td], dim=1)
        return self.g["fuse"](tokens, torch.as_tensor(goal, dtype=torch.float32, device=self.dev).view(1, 3))

    def plan(self, envs, rgb, depth, goals, poses, guide="inpaint", sem=None, ground=None, hcam=None, tilts=None, rerank=0):
        assert guide in ("inpaint", "none"), "split X-NavDP: no VJP guidance"
        n = len(envs); S = self.S
        g = np.asarray(goals, np.float32).copy(); nr = np.linalg.norm(g, axis=1, keepdims=True)
        g = np.where(nr > 25.0, g * 25.0 / np.maximum(nr, 1e-6), g)
        all_t, vals = [], []
        for j, i in enumerate(envs):
            prev = self._prev_prefix(i, poses[j][0], poses[j][1])
            cond = self._cond(i, rgb[j], depth[j], g[j])
            t_, v_ = self._sample1(cond, prev, guide)
            all_t.append(t_); vals.append(v_)
        all_t = np.stack(all_t); vals = np.stack(vals)
        out = []
        for j, i in enumerate(envs):
            v = vals[j].astype(np.float64); score = (v - v.mean()) / (v.std() + 1e-6)
            tc = np.zeros(S)
            if rerank and sem is not None:
                for s_ in range(S):
                    P = arc_resample(np.concatenate([np.zeros((1, 2)), all_t[j, s_, :, :2]], 0), 0.1, 3.0)
                    c = ground.lookup(sem[j], P, hcam[j], tilts[j])
                    tc[s_] = float(np.mean(np.where(c < 0, 0.4, SEM_COST[np.clip(c, 0, 5)].clip(0, 5))))
                score = score - 2.0 * tc
            b = int(np.argmax(score))
            P = np.concatenate([np.zeros((1, 2)), all_t[j, b, :, :2]], 0)
            self.state[i]["last"] = body_to_world(P, poses[j][0], poses[j][1])[:, :2]
            out.append((P, dict(best=b, q=[round(float(x), 3) for x in v], tc=[round(float(x), 3) for x in tc],
                                guided=int(prev[1] > 0 and guide != "none"))))
        return out

    @torch.no_grad()
    def _sample1(self, cond, prev, guide):
        net, S, dev = self.net, self.S, self.dev
        pa = torch.as_tensor(prev[0], device=dev)[None].repeat(S, 1, 1)
        vl = torch.full((S,), int(prev[1]), device=dev)
        gm = torch.as_tensor(np.array([0.5] * 6 + [0.05] * 2, np.float32), device=dev).view(-1, 1, 1) * float(prev[1] > 0)
        sch = net.noise_scheduler
        x = torch.randn((S, 24, 3), device=dev)
        for k in sch.timesteps[:]:
            part = "step_base" if k >= net.ft_step else "step_ft"
            eps = self.g[part](x, self.temb[int(k)], cond)
            if guide == "inpaint" and k <= self.gstep and prev[1] > 0:
                prev_t = sch.previous_timestep(k)
                a_t = sch.alphas_cumprod[k]; a_p = sch.alphas_cumprod[prev_t] if prev_t >= 0 else sch.one
                b_t, b_p = 1 - a_t, 1 - a_p; ca = a_t / a_p; cb = 1 - ca
                x0 = sch.step(model_output=eps, timestep=k, sample=x).pred_original_sample
                w = self.get_prefix_weights(start=0, end=vl, total=24, schedule="exp", device=dev)
                x0 = x0 + gm * w * (pa - x0)
                mu = (a_p ** 0.5 * cb / b_t) * x0 + (ca ** 0.5 * b_p / b_t) * x
                var = torch.clamp((1 - a_p) / (1 - a_t) * cb, min=1e-20)
                x = mu + var ** 0.5 * torch.randn_like(x) if prev_t >= 0 else mu
            else:
                x = sch.step(model_output=eps, timestep=k, sample=x).prev_sample
        fa = net.smooth_trajectory(x, num_points=25, smooth_factor=0.5, weight=self.wts)
        pq = net.smooth_cumulative_trajectory(torch.cumsum(x / 4.0, 1), num_points=25, smooth_factor=0.5, weight=self.wts)
        q = self.g["critic"](pq, cond).reshape(S).cpu().numpy()
        return torch.cumsum(fa / 4.0, 1).cpu().numpy(), q


# ------------------------------------------------------------------------------------------------ OmniVLA-edge / MBRA
class _Hist:
    """per-env RGB frame history at the planner's own frame spacing (in camera ticks)."""

    def __init__(self, n_ctx, every, size=96):
        self.n, self.every, self.size, self.h = n_ctx, every, size, {}

    def push(self, i, rgb_u8):
        import cv2
        im = cv2.resize(rgb_u8, (self.size, self.size), interpolation=cv2.INTER_AREA)
        h = self.h.setdefault(i, [])
        h.append(im)
        keep = self.n * self.every + 1
        if len(h) > keep: del h[:len(h) - keep]
        idx = [max(0, len(h) - 1 - self.every * k) for k in range(self.n, -1, -1)]      # oldest .. current
        return [h[j] for j in idx]


_MEAN = np.array([0.485, 0.456, 0.406], np.float32); _STD = np.array([0.229, 0.224, 0.225], np.float32)


def _norm(ims):
    return np.concatenate([((im.astype(np.float32) / 255.0 - _MEAN) / _STD).transpose(2, 0, 1) for im in ims], 0)


class OmniEdge:
    def __init__(self, device="cuda:0", every=3):
        sys.path.insert(0, os.path.join(LP_VENDOR, "omnivla"))
        from model_omnivla_edge import OmniVLA_edge
        self.net = OmniVLA_edge(context_size=5, len_traj_pred=8, learn_angle=True, obs_encoder="efficientnet-b0",
                                obs_encoding_size=1024, late_fusion=False, mha_num_attention_heads=4,
                                mha_num_attention_layers=4, mha_ff_dim_factor=4)
        sd = torch.load(os.path.join(LP_WEIGHTS, "omnivla_edge", "omnivla-edge.pth"), map_location="cpu")
        self.net.load_state_dict(sd, strict=True)
        self.net.to(device).eval()
        self.dev = device; self.hist = _Hist(5, every, 96)
        self.params = sum(p.numel() for p in self.net.parameters())
        import torchvision.transforms as T
        self.map_tf = T.Compose([T.ToTensor(), T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])

    def reset(self, i):
        self.hist.h.pop(i, None)

    @torch.no_grad()
    def plan(self, envs, rgb, goals):
        import cv2
        obs, cur224, mapi, gimg = [], [], [], []
        black = ((np.zeros((96, 96, 3), np.float32) - _MEAN) / _STD).transpose(2, 0, 1)      # dummy satellite tiles
        for j, i in enumerate(envs):
            ims = self.hist.push(i, rgb[j]); o = _norm(ims); obs.append(o)
            cur224.append(_norm([cv2.resize(rgb[j], (224, 224), interpolation=cv2.INTER_AREA)]))
            mapi.append(np.concatenate([black, black, o[-3:]], 0)); gimg.append(o[-3:])      # goal image masked (modality 4)
        T_ = lambda a: torch.as_tensor(np.stack(a), device=self.dev)
        g = np.asarray(goals, np.float64)[:, :2]
        r = np.linalg.norm(g, axis=1, keepdims=True); g = np.where(r > 30, g * 30 / r, g)
        ang = np.arctan2(g[:, 1], g[:, 0])
        gp = torch.as_tensor(np.stack([g[:, 0] / 0.1, g[:, 1] / 0.1, np.cos(ang), np.sin(ang)], 1), dtype=torch.float32, device=self.dev)
        n = len(envs)
        act, _, _ = self.net(T_(obs), gp, T_(mapi), T_(gimg), torch.full((n,), 4, device=self.dev, dtype=torch.long),
                             torch.zeros((n, 512), device=self.dev), T_(cur224))
        wp = act.float().cpu().numpy()[:, :, :2] * 0.1
        return [(extend(np.concatenate([np.zeros((1, 2)), wp[j]], 0)), dict(end_m=round(float(np.hypot(*wp[j, -1])), 3))) for j in range(n)]


class MBRA:
    def __init__(self, device="cuda:0", every=2):
        import onnxruntime as ort
        ort.set_default_logger_severity(3)
        prov = [("CUDAExecutionProvider", {"device_id": 0})] if "CUDAExecutionProvider" in ort.get_available_providers() else []
        self.sess = ort.InferenceSession(os.path.join(LP_WEIGHTS, "zoo_mbra", "mbra.onnx"), providers=prov + ["CPUExecutionProvider"])
        self.inp = [x.name for x in self.sess.get_inputs()]
        self.hist = _Hist(5, every, 96); self.params = None

    def reset(self, i):
        self.hist.h.pop(i, None)

    def plan(self, envs, rgb, goals):
        out = []
        for j, i in enumerate(envs):
            o = _norm(self.hist.push(i, rgb[j]))[None].astype(np.float32)
            x, y = float(goals[j][0]), float(goals[j][1]); a = math.atan2(y, x)
            gp = np.array([[x / 0.8, y / 0.8, math.cos(a), math.sin(a)]], np.float32)
            wp = self.sess.run(None, {self.inp[0]: o, self.inp[1]: gp})[0][0, :, :2] * 0.8
            out.append((np.concatenate([np.zeros((1, 2)), wp], 0), {}))
        return out


# ------------------------------------------------------------------------------------------------ post-processing
class Post:
    def __init__(self):
        self.prev = {}; self.mppi = {}

    def reset(self, i):
        self.prev.pop(i, None); self.mppi.pop(i, None)

    def smooth(self, i, t, Pw, tau, pos):
        """Pw (n, 2) world path. Blend by arc length from the point of each path nearest the robot."""
        A = arc_resample(Pw, 0.1)
        st = self.prev.get(i)
        if st is not None and tau > 0:
            Q, tq = st
            jq = int(np.argmin(np.hypot(Q[:, 0] - pos[0], Q[:, 1] - pos[1]))); Q = Q[jq:]
            ja = int(np.argmin(np.hypot(A[:, 0] - pos[0], A[:, 1] - pos[1])))
            head, A2 = A[:ja], A[ja:]
            m = min(len(A2), len(Q))
            if m >= 3:
                a = (t - tq) / (tau + (t - tq))
                A2 = A2.copy(); A2[:m] = Q[:m] + a * (A2[:m] - Q[:m])
                A = np.concatenate([head, A2], 0)
        self.prev[i] = (A, t)
        return A

    @staticmethod
    def spline(P, s_per_pt=0.02):
        from scipy.interpolate import splprep, splev
        P = np.asarray(P, np.float64)
        if len(P) < 5:
            return P
        try:
            tck, u = splprep(P[:, :2].T, s=s_per_pt * len(P), k=3)
            x, y = splev(np.linspace(0, 1, len(P)), tck)
            return np.stack([x, y], 1)
        except Exception:
            return P

    def mppi_refine(self, i, prior_body, goal_body, sem, ground, h, Rt, v, cfg=None, rng=None):
        """prior_body (n,2) path, goal_body (2,), sem (H,W) class image -> refined body-frame path (31,2), cost info."""
        c = dict(K=512, T=30, dt=0.1, sig=0.6, lam=1.0, w_prior=2.0, w_goal=1.0, w_dw=0.2, wmax=0.785, res=0.1)
        if cfg: c.update(cfg)
        rng = rng or np.random
        K, T, dt = c["K"], c["T"], c["dt"]
        # body-frame grid 0..6.5 m ahead, +-3.2 m, class by inverse perspective
        gx = np.arange(0.0, 6.5, c["res"]); gy = np.arange(-3.2, 3.2 + 1e-9, c["res"])
        GX, GY = np.meshgrid(gx, gy, indexing="ij")
        cls = ground.lookup(sem, np.stack([GX.ravel(), GY.ravel()], 1), h, Rt).reshape(GX.shape)
        cost = np.where(cls < 0, 0.4, SEM_COST[np.clip(cls, 0, 5)]).astype(np.float32)
        cost[GX < 0.5] = np.minimum(cost[GX < 0.5], 0.4)          # under / just ahead of the robot: not visible
        U0 = self.mppi.get(i)
        U0 = np.zeros(T) if U0 is None else np.r_[U0[1:], U0[-1]]
        # seeds: warm start, pure pursuit of the prior, straight
        def pp_controls(P):
            x = y = th = 0.0; u = np.zeros(T)
            for k in range(T):
                q = point_at_arc(np.vstack([[x, y], P[np.argmin(np.hypot(P[:, 0] - x, P[:, 1] - y)):]]), 1.0)
                dx, dy = q[0] - x, q[1] - y; al = math.atan2(dy, dx) - th
                al = (al + math.pi) % (2 * math.pi) - math.pi
                u[k] = np.clip(2 * v * math.sin(al) / 1.0, -c["wmax"], c["wmax"])
                th += u[k] * dt; x += v * math.cos(th) * dt; y += v * math.sin(th) * dt
            return u
        Pp = arc_resample(prior_body, 0.1)
        seeds = [U0, pp_controls(Pp), np.zeros(T)]
        E = rng.standard_normal((K, T)) * c["sig"]
        U = np.concatenate([np.stack(seeds), seeds[0][None] + E[len(seeds):]], 0)
        U = np.clip(U, -c["wmax"], c["wmax"])
        th = np.cumsum(U * dt, 1); X = np.cumsum(v * np.cos(th) * dt, 1); Y = np.cumsum(v * np.sin(th) * dt, 1)
        ix = np.clip(np.round((X - gx[0]) / c["res"]).astype(int), 0, len(gx) - 1)
        iy = np.clip(np.round((Y - gy[0]) / c["res"]).astype(int), 0, len(gy) - 1)
        Jmap = cost[ix, iy].sum(1) * dt
        from scipy.spatial import cKDTree
        dprior = cKDTree(Pp).query(np.stack([X.ravel(), Y.ravel()], 1))[0].reshape(X.shape)
        Jp = c["w_prior"] * (np.minimum(dprior, 1.5) ** 2).sum(1) * dt
        Jg = c["w_goal"] * np.hypot(X[:, -1] - goal_body[0], Y[:, -1] - goal_body[1])
        Jdw = c["w_dw"] * (np.diff(np.c_[U0[:1].repeat(K)[:, None], U], axis=1) ** 2).sum(1)
        J = Jmap + Jp + Jg + Jdw
        w = np.exp(-(J - J.min()) / c["lam"]); w /= w.sum()
        Ustar = (w[:, None] * U).sum(0)
        self.mppi[i] = Ustar
        th = np.cumsum(Ustar * dt); X1 = np.cumsum(v * np.cos(th) * dt); Y1 = np.cumsum(v * np.sin(th) * dt)
        P = np.concatenate([np.zeros((1, 2)), np.stack([X1, Y1], 1)], 0)
        # extend past the horizon along the prior's end direction so the follower's look-ahead always has a target
        if np.hypot(*P[-1]) < 3.5:
            d = P[-1] - P[-2]; d = d / (np.linalg.norm(d) + 1e-9)
            P = np.concatenate([P, P[-1] + np.arange(1, 16)[:, None] * 0.1 * d], 0)
        return P, dict(J=round(float(J.min()), 3), Jmap=round(float((w * Jmap).sum()), 3))


# ------------------------------------------------------------------------------------------------ follower
class PurePursuit:
    def __init__(self, n, vmax=1.0, L_s=1.5, L_lo=1.5, L_hi=3.0, wmax=0.785, wacc=2.0, acc=1.25, turn_thr=0.7,
                 slow_dist=0.3):
        self.vmax = np.full(n, float(vmax)); self.v = np.zeros(n); self.w = np.zeros(n)
        self.c = dict(L_s=L_s, L_lo=L_lo, L_hi=L_hi, wmax=wmax, wacc=wacc, acc=acc, turn_thr=turn_thr, slow_dist=slow_dist)
        self.tgt = np.zeros((n, 2))

    def compute(self, i, path_w, pos, quat, dt):
        c = self.c
        if path_w is None or len(path_w) < 2:
            self.v[i] = max(0.0, self.v[i] - c["acc"] * dt); self.w[i] = 0.0
            return float(self.v[i]), 0.0
        yw = yaw_of(quat)
        P = world_to_body(path_w, pos, yw)
        j = int(np.argmin(np.hypot(P[:, 0], P[:, 1])))
        P = np.vstack([[0.0, 0.0], P[j:]])
        vm = float(self.vmax[i]); L = float(np.clip(c["L_s"] * vm, c["L_lo"], c["L_hi"]))
        # weave-diag RECOMMENDED_FOLLOWER.md (2026-12-03): target = the farthest plan point within L of the base
        dd = np.hypot(P[:, 0], P[:, 1]); inside = np.where(dd <= L)[0]
        tg = P[inside[np.argmax(dd[inside])]] if len(inside) else P[-1]
        self.tgt[i] = tg
        al = math.atan2(tg[1], tg[0]); Ld = L
        vt = vm
        dend = float(np.hypot(*P[-1]))
        if dend < c["slow_dist"]: vt = vm * dend / c["slow_dist"]
        if abs(al) > c["turn_thr"]:
            vt = 0.0; wt = math.copysign(c["wmax"], al)
        else:
            wt = 2.0 * max(self.v[i], 0.3) * math.sin(al) / Ld
        self.v[i] += float(np.clip(vt - self.v[i], -c["acc"] * dt, c["acc"] * dt))
        wt = float(np.clip(wt, -c["wmax"], c["wmax"]))
        self.w[i] += float(np.clip(wt - self.w[i], -c["wacc"] * dt, c["wacc"] * dt))
        return float(self.v[i]), float(self.w[i])


# ------------------------------------------------------------------------------------------------ compute (MACs)
def count_macs(fn):
    """MACs of one call (torch FlopCounterMode: FLOPs / 2)."""
    from torch.utils.flop_counter import FlopCounterMode
    fc = FlopCounterMode(display=False)
    with fc:
        fn()
    return fc.get_total_flops() / 2.0


def onnx_macs(path, feeds):
    """Conv / Gemm / MatMul MACs of an ONNX graph for the given input shapes (shape inference)."""
    import onnx
    from onnx import shape_inference
    m = onnx.load(path)
    for inp in m.graph.input:
        if inp.name in feeds:
            dims = inp.type.tensor_type.shape.dim
            for d, v in zip(dims, feeds[inp.name]):
                d.ClearField("dim_param"); d.dim_value = v
    m = shape_inference.infer_shapes(m)
    shp = {}
    for vi in list(m.graph.value_info) + list(m.graph.input) + list(m.graph.output):
        shp[vi.name] = [d.dim_value for d in vi.type.tensor_type.shape.dim]
    for t in m.graph.initializer:
        shp[t.name] = list(t.dims)
    tot = 0.0
    for nd in m.graph.node:
        try:
            if nd.op_type == "Conv":
                o = shp[nd.output[0]]; w = shp[nd.input[1]]
                tot += np.prod(o) * np.prod(w[1:])
            elif nd.op_type in ("Gemm", "MatMul"):
                a = shp[nd.input[0]]; b = shp[nd.input[1]]; o = shp[nd.output[0]]
                tot += np.prod(o) * a[-1]
        except (KeyError, IndexError):
            pass
    return float(tot)
