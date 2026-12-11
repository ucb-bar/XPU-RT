"""Dynamic-obstacle-aware layers for the ViPlanner arms (forest-dyn-aware study, XPU-RT forest_dog).

Two layers, each optional per arm (arm key "aware"), both on the CPU:

1. Velocity-aware person safety layer (aware.gate = "ttc"), replacing the corridor-and-range gate of vip_safety.py:
   - the person detector (YOLO, persons only) runs at its own rate det_hz on the latest camera frame; its result
     reaches the tracker det_ms + det_lat_ms after capture (modelled NPU time + an added latency rung);
   - each box is ranged with the arm's own metric depth when the frame is also a planning frame (depth quantile q in the
     box's central region, + 0.15 m to the body centre); otherwise monocularly: box bottom on the ground plane under the
     robot (known camera height) and box height with a 1.75 m person prior, averaged when both are usable;
   - multi-object tracking in the world frame: one constant-velocity Kalman filter per person (white-noise acceleration
     q_acc), greedy nearest-neighbour association inside a gate, tracks confirmed after conf_hits hits, coasted for
     coast_in s while their predicted position is in the camera's view and coast_out s outside it, updated with the
     capture time stamp of each detection (latency-compensated);
   - time-to-collision gate at the control rate: for candidate forward speeds f x v (f in speeds), the robot is moved
     along the path the follower is tracking (speed ramp at accel from the measured speed), each confirmed track along
     its constant-velocity prediction with radius 0.25 + min(r_cap, sig_k * (sigma_p + sigma_v * tau)) over horizon s
     (gate v2: a track whose speed is below max(v_static, 2 sigma_v) is held static with radius 0.25 + min(r_cap, sigma_p));
     a candidate conflicts when the footprint clearance (Go1 0.66 x 0.30 m) drops below margin_on. The largest
     conflict-free f is the speed limit; a higher f is taken back only after it has been free with margin_off for
     hold_up s (hysteresis); no conflict-free candidate -> stop (forward speed 0, the planner's yaw rate kept).

2. Obstacle-aware path following (aware.follow = "obs"): a short-horizon obstacle check from the arm's own metric
   depth (released with the plan, i.e. after the planning chain's latency):
   - the depth image (stride px) is back-projected; points 0.3-4.5 m ahead get a height above the local ground
     (per 0.5 m range bin, the 15th height percentile, clipped to a 30 % slope from the ground under the robot);
     points h_min-1.2 m above it are obstacle returns, points < 0.06 m ground returns;
   - a world-frame grid (cell m) holds a hit count per cell: +1 per frame with >= 2 obstacle returns in the cell (max 3),
     -1 per frame with ground returns and no obstacle return; a cell is occupied at count >= 2 and for mem_s after it
     was last hit and not seen free; returns within 0.6 m of a confirmed person track are left out (persons are the
     gate's business) when the arm also tracks;
   - at the control rate, the tracked path (ViPlanner's, as the follower would use it) is shifted laterally by
     d in offsets, blended in over the first blend_m; a candidate is blocked when an occupied cell lies within
     tube_m of its centreline over the first look_m; the free candidate with the smallest |d| + 0.5 |d - d_prev| is
     followed (the current one is kept while it is free); if every candidate is blocked, the robot stops when the
     least-blocked one is blocked within its stopping distance + 0.4 m, otherwise slows to half speed.

Arm key (all optional):
  "aware": {"gate": "ttc" | "corridor", "follow": "obs" | "vip", "det": "yolov8n@320", "det_hz": 10, "det_ms": 0.565,
            "det_lat_ms": 0.0, "conf": 0.25, ...any constant of DEF}
gate "corridor" leaves the person layer to the arm's "safety" key (vip_safety.Gate, the baseline).
"""
import math
import time

import numpy as np

FOOT_HALF = (0.33, 0.15)
PERSON_R = 0.25
DEF = dict(gate="ttc", follow="vip", det="yolov8n@320", conf=0.25, det_hz=10.0, det_ms=0.565, det_lat_ms=0.0, q=0.25,
           # tracker
           q_acc=1.5, conf_hits=2, coast_in=0.5, coast_out=1.2, assoc_m=1.0, body_off=0.15, h_person=1.75,
           # TTC gate
           horizon=3.0, tau_step=0.1, speeds=[1.0, 0.6, 0.3, 0.0], accel=1.3, margin_on=0.20, margin_off=0.35,
           hold_up=0.4, sig_k=1.0, r_cap=0.3, static_test=1, v_static=0.3,
           # obstacle-aware follower
           cell=0.1, stride=6, h_min=0.10, obs_mode="vert", vgap=2, v_min=0.03, r_max=2.5, min_span=0.12, react_m=2.1, far_f=1.0, clear_min=1.0, mem_s=4.0, tube_m=0.30, look_m=3.0, blend_m=0.8,
           offsets=[0.0, 0.25, -0.25, 0.5, -0.5])


def foot_clear(px, py, yaw, ax, ay, r):
    c, s = math.cos(yaw), math.sin(yaw)
    dx, dy = np.asarray(ax) - px, np.asarray(ay) - py
    xb, yb = c * dx + s * dy, -s * dx + c * dy
    ex = np.maximum(np.abs(xb) - FOOT_HALF[0], 0.0); ey = np.maximum(np.abs(yb) - FOOT_HALF[1], 0.0)
    return np.hypot(ex, ey) - r


# ----------------------------------------------------------------------------------------------------------- ranging
def measure_boxes(boxes, depth, K, cpos, R, h_cam, q=0.25, body_off=0.15, h_person=1.75, H=360, W=640):
    """boxes (n, 5) [x0, y0, x1, y1, conf]; depth (H, W) metric z-depth or None; K 3x3; cpos (3,) camera position;
    R (3, 3) camera world-convention frame (x fwd, y left, z up) -> world; h_cam camera height above the ground.
    -> list of (x_w, y_w, sigma_m, src) with src "depth" | "mono"."""
    fx, fy, cx, cy = float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])
    out = []
    for x0, y0, x1, y1, _ in boxes:
        uc = 0.5 * (x0 + x1)
        rng = None; src = None
        if depth is not None:
            bw, bh = x1 - x0, y1 - y0
            u0, u1 = int(max(0, x0 + 0.25 * bw)), int(min(W, x1 - 0.25 * bw + 1))
            v0, v1 = int(max(0, y0 + 0.2 * bh)), int(min(H, y1 - 0.2 * bh + 1))
            patch = depth[v0:v1, u0:u1]
            patch = patch[np.isfinite(patch) & (patch > 0.05)]
            if patch.size:
                rng = float(np.quantile(patch, q)) + body_off; src = "depth"
        if rng is None:
            est = []
            if y1 < H - 3:      # feet visible: the box bottom on the ground plane under the robot
                d = R @ np.array([1.0, -(uc - cx) / fx, -(y1 - cy) / fy])
                if d[2] < -0.01:
                    est.append(h_cam / -d[2])      # forward camera-frame coordinate of the ground hit
            if y0 > 2 and y1 - y0 > 8:      # head visible: height prior
                est.append(fy * h_person / (y1 - y0))
            if not est:
                continue
            rng = float(np.mean(est)) + body_off; src = "mono"
        pc = np.array([rng, -(uc - cx) / fx * rng, 0.0])
        pw = cpos + R @ pc
        sig = 0.10 + 0.04 * rng if src == "depth" else 0.15 + 0.10 * rng
        out.append((float(pw[0]), float(pw[1]), sig, src))
    return out


# ----------------------------------------------------------------------------------------------------------- tracker
class Track:
    __slots__ = ("x", "P", "t", "hits", "t_last", "id", "conf", "t_born", "n_upd")


class Tracker:
    def __init__(self, s):
        self.s = s; self.tracks = []; self.nid = 0

    def _predict(self, tr, t):
        dt = t - tr.t
        if dt <= 0:
            return
        F = np.eye(4); F[0, 2] = F[1, 3] = dt
        G = np.array([[0.5 * dt * dt, 0], [0, 0.5 * dt * dt], [dt, 0], [0, dt]])
        tr.x = F @ tr.x; tr.P = F @ tr.P @ F.T + (self.s["q_acc"] ** 2) * (G @ G.T); tr.t = t

    def state_at(self, tr, t):
        dt = max(0.0, t - tr.t)
        F = np.eye(4); F[0, 2] = F[1, 3] = dt
        G = np.array([[0.5 * dt * dt, 0], [0, 0.5 * dt * dt], [dt, 0], [0, dt]])
        return F @ tr.x, F @ tr.P @ F.T + (self.s["q_acc"] ** 2) * (G @ G.T)

    def update(self, t, meas):
        """t: capture time of the frame; meas list of (x, y, sigma, src). Returns (n_new, n_matched)."""
        for tr in self.tracks:
            self._predict(tr, t)
        free = list(range(len(self.tracks))); pairs = []
        for mi, (mx, my, sg, _) in enumerate(meas):
            for ti in free:
                tr = self.tracks[ti]
                d = math.hypot(mx - tr.x[0], my - tr.x[1])
                g = max(self.s["assoc_m"], 3.0 * math.sqrt(0.5 * (tr.P[0, 0] + tr.P[1, 1])))
                if d < g:
                    pairs.append((d, mi, ti))
        pairs.sort(); um, ut = set(), set()
        for d, mi, ti in pairs:
            if mi in um or ti in ut:
                continue
            um.add(mi); ut.add(ti)
            tr = self.tracks[ti]; mx, my, sg, _ = meas[mi]
            Hm = np.zeros((2, 4)); Hm[0, 0] = Hm[1, 1] = 1.0
            S = Hm @ tr.P @ Hm.T + np.eye(2) * sg * sg
            Kg = tr.P @ Hm.T @ np.linalg.inv(S)
            tr.x = tr.x + Kg @ (np.array([mx, my]) - Hm @ tr.x); tr.P = (np.eye(4) - Kg @ Hm) @ tr.P
            tr.hits += 1; tr.t_last = t; tr.n_upd += 1
            if tr.hits >= self.s["conf_hits"]:
                tr.conf = True
        nn = 0
        for mi, (mx, my, sg, _) in enumerate(meas):
            if mi in um:
                continue
            tr = Track(); tr.x = np.array([mx, my, 0.0, 0.0]); tr.P = np.diag([sg * sg, sg * sg, 1.5 ** 2, 1.5 ** 2])
            tr.t = tr.t_last = tr.t_born = t; tr.hits = 1; tr.n_upd = 1; tr.id = self.nid; self.nid += 1
            tr.conf = self.s["conf_hits"] <= 1
            self.tracks.append(tr); nn += 1
        return nn, len(um)

    def prune(self, t, in_view):
        """in_view(x, y) -> bool: predicted position inside the camera's view (coast_in) or not (coast_out)."""
        keep = []
        for tr in self.tracks:
            age = t - tr.t_last
            if not tr.conf:
                if age <= max(0.5, self.s["coast_in"]):
                    keep.append(tr)
                continue
            x, _ = self.state_at(tr, t)
            lim = self.s["coast_in"] if in_view(x[0], x[1]) else self.s["coast_out"]
            if age <= lim:
                keep.append(tr)
        self.tracks = keep


# ----------------------------------------------------------------------------------------------------------- paths
def path_samples(path_w, pos, yaw, look, step=0.1):
    """robot-anchored polyline: the robot position, then the path points ahead of it; resampled every step m up to look.
    -> (n, 2) points, (n,) arclengths, (n, 2) unit tangents."""
    c, s = math.cos(yaw), math.sin(yaw)
    pts = [np.asarray(pos[:2], float)]
    if path_w is not None and len(path_w) > 1:
        P = np.asarray(path_w, float)[:, :2]
        fwd = (P[:, 0] - pos[0]) * c + (P[:, 1] - pos[1]) * s
        for p_, f_ in zip(P, fwd):
            if f_ > 0.15:
                pts.append(p_)
    if len(pts) < 2:
        pts.append(pts[0] + np.array([c, s]) * look)
    pts = np.array(pts)
    seg = np.diff(pts, axis=0); sl = np.linalg.norm(seg, axis=1)
    m = sl > 1e-6; pts = np.concatenate([pts[:1], pts[1:][m]]); seg = seg[m]; sl = sl[m]
    if len(sl) == 0:
        pts = np.array([pts[0], pts[0] + np.array([c, s]) * look]); seg = np.diff(pts, axis=0); sl = np.linalg.norm(seg, axis=1)
    cum = np.concatenate([[0.0], np.cumsum(sl)])
    if cum[-1] < look:      # extend along the last segment
        pts = np.concatenate([pts, pts[-1:] + seg[-1:] / sl[-1] * (look - cum[-1])]); cum = np.concatenate([cum, [look]])
        seg = np.diff(pts, axis=0); sl = np.linalg.norm(seg, axis=1)
    ss = np.arange(0.0, look + 1e-9, step)
    k = np.clip(np.searchsorted(cum, ss, side="right") - 1, 0, len(sl) - 1)
    u = seg[k] / sl[k, None]
    xy = pts[k] + u * (ss - cum[k])[:, None]
    return xy, ss, u


def speed_profile(v0, vt, accel, taus):
    """distance travelled at times taus with a linear ramp from v0 to vt at accel."""
    tr = abs(vt - v0) / max(accel, 1e-6)
    a = math.copysign(accel, vt - v0) if tr > 0 else 0.0
    d = np.where(taus <= tr, v0 * taus + 0.5 * a * taus ** 2, v0 * tr + 0.5 * a * tr ** 2 + vt * (taus - tr))
    return np.maximum(d, 0.0)


# ----------------------------------------------------------------------------------------------------------- the layer
class Aware:
    """per-arm aware layers for env ids idx (spec dicts with DEF defaults)."""

    def __init__(self, idx, specs, dets, vnom):
        self.idx = list(idx)
        self.spec = {i: dict(DEF, **specs[i]) for i in idx}
        self.dets = dets      # det string -> detector (vip_safety.Detector or board), shared
        self.vnom = {i: float(vnom[i]) for i in idx}
        self.trk = {i: Tracker(self.spec[i]) for i in idx}
        self.f = {i: 1.0 for i in idx}; self.f_free_since = {i: {} for i in idx}
        self.occ = {i: {} for i in idx}      # cell -> [count, t_last_hit]
        self.occ_arr = {i: (np.zeros((0, 2)), np.zeros(0)) for i in idx}      # occupied cell centres, last-hit times
        self.d_cur = {i: 0.0 for i in idx}; self.obs_f = {i: 1.0 for i in idx}; self.t_sel = {i: -1e9 for i in idx}; self.t_free0 = {i: None for i in idx}
        self._halted = {i: False for i in idx}
        self.pend = {i: [] for i in idx}      # (release t, fn)
        self.log = {i: dict(spec={k: v for k, v in self.spec[i].items()}, det_frames=0, det_ms_gpu=0.0, meas_depth=0, meas_mono=0,
                            boxes=0, tracks=0, conf_tracks=0, halts=0, halt_s=0.0, slow_s=0.0, halt_t=[], f_log=[],
                            cpu_ms=dict(track=0.0, gate=0.0, map=0.0, select=0.0), n=dict(track=0, gate=0, map=0, select=0),
                            shift_s=0.0, block_stops=0, block_s=0.0, block_t=[], d_log=[], t_det={}, verr=[], perr=[])
                    for i in idx}

    # ---- release of observations whose time has come (call every sim step)
    def release(self, t):
        for i in self.idx:
            P = self.pend[i]
            if P and P[0][0] <= t + 1e-9:
                due = [p for p in P if p[0] <= t + 1e-9]; self.pend[i] = [p for p in P if p[0] > t + 1e-9]
                for _, fn in sorted(due, key=lambda p: p[0]):
                    fn()

    # ---- person detection on a camera frame (call at the frame's capture time t for the env ids due)
    def detect(self, t, envs, rgb_u8, depth_by_env, K, cpos, Rc, hcam):
        """envs: env ids; rgb_u8 (n, H, W, 3) torch uint8; depth_by_env {i: (H, W) np metric depth} for planning frames;
        cpos (n, 3), Rc (n, 3, 3), hcam (n,) numpy."""
        by = {}
        for j, i in enumerate(envs):
            by.setdefault((self.spec[i]["det"], self.spec[i]["conf"]), []).append(j)
        H, W = rgb_u8.shape[1:3]
        for (d, conf), jj in by.items():
            t0 = time.perf_counter()
            boxes = self.dets[d](rgb_u8[jj], conf)
            ms = 1e3 * (time.perf_counter() - t0) / len(jj)
            for b, j in zip(boxes, jj):
                i = envs[j]; s = self.spec[i]; L = self.log[i]
                L["det_frames"] += 1; L["det_ms_gpu"] += ms; L["boxes"] += len(b)
                dep = depth_by_env.get(i)
                meas = measure_boxes(b, dep, K, cpos[j], Rc[j], float(hcam[j]), s["q"], s["body_off"], s["h_person"], H, W)
                L["meas_depth"] += sum(m[3] == "depth" for m in meas); L["meas_mono"] += sum(m[3] == "mono" for m in meas)
                rel = t + (float(s["det_ms"]) + float(s["det_lat_ms"])) / 1e3
                self.pend[i].append((rel, (lambda i=i, tf=t, meas=meas: self._track(i, tf, meas))))

    def _track(self, i, tf, meas):
        t0 = time.perf_counter()
        nn, _ = self.trk[i].update(tf, meas)
        L = self.log[i]; L["tracks"] += nn
        L["cpu_ms"]["track"] += 1e3 * (time.perf_counter() - t0); L["n"]["track"] += 1

    def confirmed(self, i, t):
        out = []
        for tr in self.trk[i].tracks:
            if tr.conf:
                x, P = self.trk[i].state_at(tr, t)
                out.append((tr, x, P))
        return out

    # ---- TTC gate (call at the control rate); returns the speed limit factor f
    def gate(self, i, t, pos, yaw, v_meas, path_w, in_view):
        s = self.spec[i]
        t0 = time.perf_counter()
        self.trk[i].prune(t, in_view)
        tracks = self.confirmed(i, t)
        L = self.log[i]
        L["conf_tracks"] = max(L["conf_tracks"], len(tracks))
        taus = np.arange(0.0, s["horizon"] + 1e-9, s["tau_step"])
        free_on, free_off = {}, {}
        if not tracks:
            for f in s["speeds"]:
                free_on[f] = free_off[f] = True
        else:
            vn = self.vnom[i]
            xy, ss, u = path_samples(path_w, pos, yaw, look=max(0.5, vn * s["horizon"] + 0.5), step=0.05)
            hdg = np.arctan2(u[:, 1], u[:, 0])
            PX = []
            for tr, x, P in tracks:
                sp = math.sqrt(max(0.0, 0.5 * (P[0, 0] + P[1, 1]))); sv = math.sqrt(max(0.0, 0.5 * (P[2, 2] + P[3, 3])))
                spd = math.hypot(x[2], x[3])
                if s["static_test"] and spd < max(s["v_static"], 2.0 * sv):      # not significantly moving: static
                    r = PERSON_R + np.full_like(taus, min(s["r_cap"], s["sig_k"] * sp))
                    PX.append((np.full_like(taus, x[0]), np.full_like(taus, x[1]), r))
                else:
                    r = PERSON_R + np.minimum(s["r_cap"], s["sig_k"] * (sp + sv * taus))
                    PX.append((x[0] + x[2] * taus, x[1] + x[3] * taus, r))
            for f in s["speeds"]:
                dist = speed_profile(max(0.0, v_meas), f * vn, s["accel"], taus)
                k = np.clip(np.searchsorted(ss, dist), 0, len(ss) - 1)
                rx, ry = xy[k, 0], xy[k, 1]
                ry_ = np.where(dist < 0.15, yaw, hdg[k])      # near the robot: its own heading
                cmin = np.inf
                for ax, ay, r in PX:
                    c, sn = np.cos(ry_), np.sin(ry_)
                    dx, dy = ax - rx, ay - ry
                    xb, yb = c * dx + sn * dy, -sn * dx + c * dy
                    cl = np.hypot(np.maximum(np.abs(xb) - FOOT_HALF[0], 0), np.maximum(np.abs(yb) - FOOT_HALF[1], 0)) - r
                    cmin = min(cmin, float(cl.min()))
                free_on[f] = cmin >= s["margin_on"]; free_off[f] = cmin >= s["margin_off"]
        best = 0.0
        for f in sorted(s["speeds"], reverse=True):
            if free_on[f]:
                best = f; break
        fs = self.f_free_since[i]
        for f in s["speeds"]:
            if free_off[f]:
                fs.setdefault(f, t)
            else:
                fs.pop(f, None)
        cur = self.f[i]
        if best < cur:
            cur = best
        elif best > cur:      # raise only to a level free with margin_off for hold_up s
            up = [f for f in sorted(s["speeds"], reverse=True) if cur < f <= best and f in fs and t - fs[f] >= s["hold_up"]]
            if up:
                cur = up[0]
        if cur != self.f[i] and len(L["f_log"]) < 2000:
            L["f_log"].append((round(t, 2), cur))
        self.f[i] = cur
        L["cpu_ms"]["gate"] += 1e3 * (time.perf_counter() - t0); L["n"]["gate"] += 1
        return cur

    # ---- obstacle map from the arm's metric depth (call when the plan made from that frame is released)
    def map_update(self, i, t, depth, K, cpos, Rc, hcam, persons_xy=()):
        s = self.spec[i]
        t0 = time.perf_counter()
        H, W = depth.shape; st = int(s["stride"])
        vv, uu = np.mgrid[st // 2:H:st, st // 2:W:st]
        z = depth[vv, uu].astype(np.float64)
        if s["obs_mode"] == "vert":
            return self._map_vert(i, t, z, uu, vv, K, cpos, Rc, hcam, persons_xy, t0)
        ok = np.isfinite(z) & (z > 0.3) & (z < s["r_max"])
        z, uu, vv = z[ok], uu[ok], vv[ok]
        fx, fy, cx, cy = float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])
        pc = np.stack([z, -(uu - cx) / fx * z, -(vv - cy) / fy * z], -1)
        pw = pc @ Rc.T + cpos
        gz0 = float(cpos[2]) - hcam
        hz = np.full(len(z), np.nan)
        bins = np.floor(z / 0.5).astype(int)
        for b in np.unique(bins):
            m = (bins == b) & (np.abs(pc[:, 1]) < 2.5)
            if m.sum() < 8:
                m = bins == b
            g = float(np.percentile(pw[m, 2], 15)) if m.any() else gz0
            xm = 0.5 * (b + 0.5)
            g = min(max(g, gz0 - 0.3 * xm), gz0 + 0.3 * xm)
            hz[bins == b] = pw[bins == b, 2] - g
        cell = s["cell"]
        ob = (hz > s["h_min"]) & (hz < 1.2); gr = (hz < 0.06) & (z > s["clear_min"])
        if len(persons_xy):
            Pp = np.asarray(persons_xy, float)
            dmin = np.min(np.hypot(pw[:, 0:1] - Pp[None, :, 0], pw[:, 1:2] - Pp[None, :, 1]), axis=1)
            ob &= dmin > 0.6
        self._cells(i, t, pw[ob, :2], pw[gr, :2], t0)

    def _map_vert(self, i, t, z, uu, vv, K, cpos, Rc, hcam, persons_xy, t0):
        """vertical-surface test on the sampled depth grid (rows x cols): a sample is an obstacle return when the
        surface between it and the sample vgap rows below rises at more than ~63 deg (height gain > v_min with
        horizontal change < 0.5 x height gain), it lies 0.3-4.5 m ahead and below 1.2 m above the ground under the
        robot; ground returns are samples whose surface to the sample below is flatter than ~27 deg."""
        s = self.spec[i]; g = int(s["vgap"])
        fx, fy, cx, cy = float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])
        pc = np.stack([z, -(uu - cx) / fx * z, -(vv - cy) / fy * z], -1)
        pw = pc @ Rc.T + cpos
        ok = np.isfinite(z) & (z > 0.3) & (z < s["r_max"])
        up, lo = pw[:-g], pw[g:]
        okp = ok[:-g] & ok[g:]
        dv = up[..., 2] - lo[..., 2]
        dh = np.hypot(up[..., 0] - lo[..., 0], up[..., 1] - lo[..., 1])
        gz0 = float(cpos[2]) - hcam
        vert = okp & (dv > s["v_min"]) & (dh < 0.5 * dv) & (up[..., 2] - gz0 < 1.2 + 0.3 * pc[:-g, :, 0])
        flat = okp & (np.abs(dv) < 0.5 * np.maximum(dh, 1e-3))
        ob = np.zeros(z.shape, bool); ob[:-g] |= vert; ob[g:] |= vert
        if s["min_span"] > 0:      # keep only column runs of steep samples spanning >= min_span of height
            keep = np.zeros_like(ob)
            for c_ in np.nonzero(ob.any(0))[0]:
                col = ob[:, c_]; r_ = 0; n_ = len(col)
                while r_ < n_:
                    if not col[r_]:
                        r_ += 1; continue
                    e_ = r_
                    while e_ + 1 < n_ and col[e_ + 1]:
                        e_ += 1
                    hz_ = pw[r_:e_ + 1, c_, 2]
                    if np.nanmax(hz_) - np.nanmin(hz_) >= s["min_span"]:
                        keep[r_:e_ + 1, c_] = True
                    r_ = e_ + 1
            ob = keep
        gr = np.zeros(z.shape, bool); gr[g:] |= flat
        gr &= ~ob & (z > s["clear_min"])      # near-field ground does not clear cells (objects leave the view bottom)
        P = pw[ob]
        if len(persons_xy) and len(P):
            Pp = np.asarray(persons_xy, float)
            P = P[np.min(np.hypot(P[:, 0:1] - Pp[None, :, 0], P[:, 1:2] - Pp[None, :, 1]), axis=1) > 0.6]
        self._cells(i, t, P[:, :2], pw[gr][:, :2], t0)

    def _cells(self, i, t, obs_xy, gnd_xy, t0):
        s = self.spec[i]; cell = s["cell"]
        oc = np.floor(obs_xy / cell).astype(np.int64); gc = np.floor(gnd_xy / cell).astype(np.int64)
        M = self.occ[i]
        hit = {}
        if len(oc):
            cu, cn = np.unique(oc, axis=0, return_counts=True)
            for (a, b), n in zip(cu.tolist(), cn.tolist()):
                if n >= 2:
                    hit[(a, b)] = True
        for c_ in hit:
            e = M.get(c_)
            if e is None:
                M[c_] = [1, t]
            else:
                e[0] = min(3, e[0] + 1); e[1] = t
        if len(gc):
            for a, b in np.unique(gc, axis=0).tolist():
                c_ = (a, b)
                if c_ in hit:
                    continue
                e = M.get(c_)
                if e is not None:
                    e[0] -= 1
                    if e[0] <= 0:
                        del M[c_]
        if len(M) > 6000 or (int(t * 10) % 20 == 0):      # forget old cells
            for c_ in [c_ for c_, e in M.items() if t - e[1] > s["mem_s"]]:
                del M[c_]
        occ = [((a + 0.5) * cell, (b + 0.5) * cell, e[1]) for (a, b), e in M.items() if e[0] >= 2]
        A = np.array(occ) if occ else np.zeros((0, 3))
        self.occ_arr[i] = (A[:, :2], A[:, 2])
        L = self.log[i]; L["cpu_ms"]["map"] += 1e3 * (time.perf_counter() - t0); L["n"]["map"] += 1

    def occupied(self, i, t, pos, rad=5.0):
        P, tl = self.occ_arr[i]
        if not len(P):
            return P
        m = (t - tl <= self.spec[i]["mem_s"]) & (np.hypot(P[:, 0] - pos[0], P[:, 1] - pos[1]) < rad)
        return P[m]

    # ---- obstacle-aware path selection (call at the control rate before the follower) -> (path to follow, factor)
    @staticmethod
    def _cands(path_w, pos, yaw, offsets, look, step=0.1, ahead=0.4):
        """candidate polylines: the robot position, then the path points more than `ahead` m in front of it shifted
        laterally by d (normals of the path); resampled every step m up to look. -> {d: (xy (n, 2), s (n,))}"""
        c, sn = math.cos(yaw), math.sin(yaw)
        P = np.asarray(path_w, float)[:, :2] if path_w is not None and len(path_w) > 1 else np.zeros((0, 2))
        if len(P):
            P = P[(P[:, 0] - pos[0]) * c + (P[:, 1] - pos[1]) * sn > ahead]
        if len(P) < 2:
            P = np.asarray(pos[:2], float) + np.outer([ahead + 0.5, ahead + look], [c, sn])
        tg = np.gradient(P, axis=0); tg /= np.maximum(np.linalg.norm(tg, axis=1, keepdims=True), 1e-9)
        nrm = np.stack([-tg[:, 1], tg[:, 0]], 1)
        out = {}
        for d in offsets:
            Q = np.concatenate([np.asarray(pos[:2], float)[None], P + d * nrm])
            sl = np.linalg.norm(np.diff(Q, axis=0), axis=1); m = sl > 1e-6
            Q = np.concatenate([Q[:1], Q[1:][m]]); sl = sl[m]
            cum = np.concatenate([[0.0], np.cumsum(sl)])
            if cum[-1] < look:
                u_ = (Q[-1] - Q[-2]) / max(sl[-1], 1e-9); Q = np.concatenate([Q, Q[-1:] + u_ * (look - cum[-1])])
                cum = np.concatenate([cum, [look]]); sl = np.diff(cum)
            ss = np.arange(0.0, look + 1e-9, step)
            k = np.clip(np.searchsorted(cum, ss, side="right") - 1, 0, len(sl) - 1)
            xy = Q[k] + (Q[k + 1] - Q[k]) / np.maximum(sl[k], 1e-9)[:, None] * (ss - cum[k])[:, None]
            out[d] = (xy, ss)
        return out

    def select(self, i, t, path_w, pos, yaw, v_meas):
        s = self.spec[i]
        t0 = time.perf_counter()
        O = self.occupied(i, t, pos)
        L = self.log[i]
        def done_(ret):
            L["cpu_ms"]["select"] += 1e3 * (time.perf_counter() - t0); L["n"]["select"] += 1
            return ret
        if path_w is None or (len(O) == 0 and self.d_cur[i] == 0.0):
            self.obs_f[i] = 1.0
            return done_((path_w, 1.0))
        zz = float(np.asarray(path_w)[0, 2])
        mk = lambda xy: np.concatenate([xy[::3], np.full((len(xy[::3]), 1), zz)], 1)
        if t - self.t_sel[i] < 0.1 - 1e-9:      # re-evaluated at 10 Hz; in between the current offset on the newest path
            xy, _ = self._cands(path_w, pos, yaw, [self.d_cur[i]], s["look_m"])[self.d_cur[i]]
            return done_((mk(xy), self.obs_f[i]))
        self.t_sel[i] = t
        C = self._cands(path_w, pos, yaw, s["offsets"], s["look_m"])
        if len(O):
            dmax = max(abs(d) for d in s["offsets"]) + s["tube_m"] + 0.1
            xy0 = C[0.0][0] if 0.0 in C else next(iter(C.values()))[0]
            O = O[np.min(np.hypot(xy0[:, None, 0] - O[None, :, 0], xy0[:, None, 1] - O[None, :, 1]), axis=0) < dmax]
        res = {}
        for d, (xy, ss) in C.items():
            chk = ss >= 0.2
            if not len(O):
                res[d] = np.inf; continue
            D = np.min(np.hypot(xy[chk, None, 0] - O[None, :, 0], xy[chk, None, 1] - O[None, :, 1]), axis=1)
            blk = np.nonzero((D < s["tube_m"]) & (ss[chk] <= s["react_m"]))[0]
            res[d] = float(ss[chk][blk[0]]) if len(blk) else np.inf
        dp = self.d_cur[i]
        free = [d for d in s["offsets"] if np.isinf(res[d])]
        # keep the current offset while free; otherwise the free one nearest the path, never switching sides past the
        # centreline while a same-side or centre candidate is free
        if dp in free:
            dsel = dp
            if dp != 0.0 and 0.0 in free:
                cs_, sn_ = math.cos(yaw), math.sin(yaw); Oa = self.occupied(i, t, pos, rad=1.5)
                xb_ = (Oa[:, 0] - pos[0]) * cs_ + (Oa[:, 1] - pos[1]) * sn_; yb_ = -(Oa[:, 0] - pos[0]) * sn_ + (Oa[:, 1] - pos[1]) * cs_
                yb_ = yb_ * math.copysign(1.0, -dp)      # + toward the path
                beside = bool(np.any((xb_ > -0.45) & (xb_ < 0.8) & (yb_ > -0.15) & (yb_ < abs(dp) + 0.35)))
                dsel = 0.0 if (not beside and self._clear_back(i, t)) else dp
                if beside:
                    self.t_free0[i] = None
        elif free:
            same = [d for d in free if d * dp >= 0]
            dsel = min(same or free, key=lambda d: abs(d) + 0.5 * abs(d - dp))
        else:
            dsel = max(s["offsets"], key=lambda d: (res[d], -abs(d)))
        if dsel == 0.0 or dsel * dp <= 0:
            self.t_free0[i] = None
        fb = res[dsel]
        f = 1.0
        if np.isfinite(fb):
            stop_d = v_meas * v_meas / (2 * s["accel"]) + 0.4
            f = 0.0 if fb < stop_d + 0.1 else s["far_f"]
        if f == 0.0 and self.obs_f[i] > 0.0:
            L["block_stops"] += 1
            if len(L["block_t"]) < 200:
                L["block_t"].append(round(t, 2))
        self.obs_f[i] = f
        if dsel != dp and len(L["d_log"]) < 2000:
            L["d_log"].append((round(t, 2), dsel))
        self.d_cur[i] = dsel
        return done_((mk(C[dsel][0]), f))

    def _clear_back(self, i, t, hold=0.5):
        """return to the path (offset 0) only after it has been free for hold s."""
        if self.t_free0[i] is None:
            self.t_free0[i] = t
        return t - self.t_free0[i] >= hold

    # ---- speed limit (call every sim step)
    def apply(self, i, t, dt, vx, wz):
        s = self.spec[i]
        f = (self.f[i] if s["gate"] == "ttc" else 1.0)
        lim = f * self.vnom[i]
        if s["follow"] == "obs":
            lim = min(lim, self.obs_f[i] * self.vnom[i])
        L = self.log[i]
        if s["follow"] == "obs" and self.d_cur[i] != 0.0:
            L["shift_s"] += dt
        if s["follow"] == "obs" and self.obs_f[i] == 0.0:
            L["block_s"] += dt
        if lim <= 1e-9:
            L["halt_s"] += dt
            if not self._halted[i]:
                L["halts"] += 1
                if len(L["halt_t"]) < 200:
                    L["halt_t"].append(round(t, 2))
            self._halted[i] = True
            return 0.0, wz
        self._halted[i] = False
        if lim < vx:
            L["slow_s"] += dt
            return lim, wz
        return vx, wz

    def summary(self, i):
        L = dict(self.log[i])
        L["det_ms_gpu"] = L["det_ms_gpu"] / max(1, L["det_frames"])
        L["cpu_ms_per_call"] = {k: L["cpu_ms"][k] / max(1, L["n"][k]) for k in L["cpu_ms"]}
        for k in ("halt_s", "slow_s", "shift_s", "block_s"):
            L[k] = round(L[k], 2)
        return L
