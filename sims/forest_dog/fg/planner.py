"""swnav planner (P*): one planner for the privileged (GT) and the honest stack; only its inputs differ.

Inputs every replan (default 10 Hz), one env:
  pose (x, y, yaw), centreline (a Path in the world frame, from GT or from the perception net),
  clearance(x, y) -> metres to the nearest static obstacle at flight height (GT raster or the fused learned map),
  persons [(x, y, vx, vy)] in the world frame (GT or detector tracks, incl. out-of-view memory).
Candidates: (target trail-frame offset o, speed v). Trajectory over T s: s(t) = s0 + v t, lateral l(t) moves from l0
to o at <= lat_v m/s. Hard constraints: static clearance >= c_req along the path out to s0 + v T + stop margin, and
person distance >= sep at every t (constant-velocity prediction, capped at pred_cap s). Relaxation ladder when nothing
is feasible: sep -> sep_min, c_req -> c_min; else hover at the safest offset (max person distance). Cost prefers small
|o|, little change of o and high speed.
Output: (v_fwd, v_lat, omega) body-frame commands for the cascaded controller.
"""
import math
import numpy as np


class Path:
    """Polyline in the world frame (ordered along travel) with trail-frame queries."""

    def __init__(self, xy):
        xy = np.asarray(xy, np.float64)
        d = np.hypot(*(xy[1:] - xy[:-1]).T)
        keep = np.concatenate([[True], d > 1e-6])
        self.xy = xy[keep]
        seg = self.xy[1:] - self.xy[:-1]
        self.seglen = np.hypot(seg[:, 0], seg[:, 1])
        self.seg = seg
        self.cum = np.concatenate([[0.0], np.cumsum(self.seglen)])
        self.total = float(self.cum[-1])
        self.tan = seg / self.seglen[:, None]

    def frame(self, x, y):
        """(s, lateral (left +), tangent heading) of the nearest point (scalar x, y)."""
        d = np.array([x, y]) - self.xy[:-1]
        tp = np.clip((d * self.seg).sum(1) / self.seglen ** 2, 0, 1)
        proj = self.xy[:-1] + tp[:, None] * self.seg
        dist = np.hypot(*(np.array([x, y]) - proj).T)
        k = int(dist.argmin())
        t = self.tan[k]
        lat = float(-t[1] * (x - proj[k, 0]) + t[0] * (y - proj[k, 1]))
        return float(self.cum[k] + tp[k] * self.seglen[k]), lat, float(math.atan2(t[1], t[0]))

    def point(self, s, l):
        """world (x, y) of trail-frame (s, l), arrays; beyond the ends: extrapolate along the end tangent."""
        s = np.asarray(s, np.float64); l = np.asarray(l, np.float64)
        k = np.clip(np.searchsorted(self.cum, s, side="right") - 1, 0, len(self.seglen) - 1)
        u = s - self.cum[k]
        t = self.tan[k]
        base = self.xy[k] + u[..., None] * t
        n = np.stack([-t[..., 1], t[..., 0]], -1)
        return base + l[..., None] * n


class Planner:
    def __init__(self, V=3.0, T=3.0, dt=0.1, lat_v=1.2, offsets=None, speeds=None, sep=1.0, sep_min=0.7,
                 c_req=0.30, c_min=0.15, pred_cap=3.0, stop_margin=1.0, w_off=1.0, w_chg=2.0, w_v=1.5,
                 w_clr=2.0, clr_soft=0.6, Ld=2.0, k_lat=2.0, vmax_lat=1.5, hold_patience=4.0, person_r=0.5, sep_last=0.6, c_last=0.11, grow=0.0, grow_max=1.0, w_p=0.0, p_soft=1.6, v_near=None, near_ahead=6.0, near_lat=3.0, near_behind=1.0, a_lat=None, curv_look=8.0, vgrow_max=1.0):
        self.V, self.T, self.dt, self.lat_v = V, T, dt, lat_v
        self.offsets = np.round(np.arange(-1.6, 1.601, 0.05), 3) if offsets is None else np.asarray(offsets)
        self.speeds = np.array([V, 2.25, 1.5, 1.0, 0.5, 0.0]) if speeds is None else np.asarray(speeds)
        self.speeds = np.unique(np.minimum(self.speeds, V))[::-1]
        self.sep, self.sep_min, self.c_req, self.c_min = sep, sep_min, c_req, c_min
        self.pred_cap, self.stop_margin = pred_cap, stop_margin
        self.w_off, self.w_chg, self.w_v, self.w_clr, self.clr_soft = w_off, w_chg, w_v, w_clr, clr_soft
        self.Ld, self.k_lat, self.vmax_lat, self.hold_patience = Ld, k_lat, vmax_lat, hold_patience
        self.o_prev = 0.0
        self.sep_last, self.c_last = sep_last, c_last
        self.grow, self.grow_max, self.w_p, self.p_soft = grow, grow_max, w_p, p_soft
        self.v_near, self.near_ahead, self.near_lat, self.near_behind = v_near, near_ahead, near_lat, near_behind
        self.a_lat, self.curv_look, self.vgrow_max = a_lat, curv_look, vgrow_max
        self.o_pref = 0.0
        self.v_plan = V
        self.hold_t = 0.0
        self.last = None
        self.tt = np.arange(0.0, T + 1e-9, dt)
        self.dbg = {}

    def plan(self, t, pose, path, clearance, persons):
        x, y, yaw = pose
        s0, l0, _ = path.frame(x, y)
        O = self.offsets[:, None]                                   # (no, 1)
        tau = np.maximum(np.abs(O - l0) / self.lat_v, 0.3)
        frac = np.clip(self.tt[None] / tau, 0, 1)                   # (no, nt)
        sm = frac * frac * (3 - 2 * frac)
        L = l0 + (O - l0) * sm                                      # lateral profile in time (no, nt)
        # static: clearance along the offset path in arc length (fine 0.25 m), out to s0 + V T + stop margin
        ds = 0.25
        smax = self.V * self.T + self.stop_margin
        S_ = np.arange(0.0, smax + 1e-9, ds)                        # (ns,)
        # lateral as a function of arc length for speed v: l(s) = profile at t = s / v; use the slowest that still
        # moves (conservative transition-in-space for the fastest speed is shortest), compute per speed
        res = []
        if persons is not None and len(persons):
            P_pts = np.array([tuple(q[:6]) + (0.0,) * (6 - len(q[:6])) for q in persons], np.float64)
        else:
            P_pts = np.zeros((0, 6))
        # unseen persons (age > 0): their possible position grows at `grow` m/s (reachable set), capped
        GR = np.minimum(self.grow * (P_pts[:, 4:5] + self.tt[None]), self.grow_max) * (P_pts[:, 4:5] > 0.15)   # (np, nt)
        # tracks with an uncertain velocity (6th field = growth rate, m/s): footprint grows over the horizon
        GR = GR + np.minimum(P_pts[:, 5:6] * self.tt[None], self.vgrow_max)
        tp = np.minimum(self.tt, self.pred_cap)
        PX = P_pts[:, 0:1] + P_pts[:, 2:3] * tp[None]               # (np, nt)
        PY = P_pts[:, 1:2] + P_pts[:, 3:4] * tp[None]
        vcap = self.V
        if self.v_near is not None and len(P_pts):     # pass people slowly: any person near the path ahead caps the speed
            for q in P_pts:
                sp, lp, _ = path.frame(q[0], q[1])
                if -self.near_behind < sp - s0 < self.near_ahead and abs(lp - self.o_prev) < self.near_lat:
                    vcap = min(vcap, self.v_near)
        if self.a_lat is not None:      # curvature speed limit from the (estimated) centreline ahead
            ss = s0 + np.arange(0.0, self.curv_look + 1e-9, 1.0)
            Pc = path.point(ss, np.zeros_like(ss))
            hd = np.unwrap(np.arctan2(np.diff(Pc[:, 1]), np.diff(Pc[:, 0])))
            if len(hd) > 2:
                kap = np.abs(hd[2:] - hd[:-2]).max() / 2.0
                if kap > 1e-3:
                    vcap = min(vcap, max(1.0, math.sqrt(self.a_lat / kap)))
        self.dbg_vcap = vcap
        for v in self.speeds:
            if v > vcap + 1e-6:
                continue
            if v > 0:
                tS = S_ / v
                fr = np.clip(tS[None] / tau, 0, 1); smS = fr * fr * (3 - 2 * fr)
                LS = l0 + (O - l0) * smS                            # (no, ns)
                sS = s0 + S_[None].repeat(len(O), 0)
                horizon = min(smax, v * self.T + self.stop_margin)
                msk = S_ <= horizon
            else:
                LS = np.concatenate([L, np.repeat(O, 2, 1)], 1)[:, ::3]
                sS = np.full_like(LS, s0)
                msk = np.ones(LS.shape[1], bool)
            W = path.point(sS, LS)                                  # (no, ns, 2)
            C = clearance(W[..., 0], W[..., 1])
            C = np.where(msk[None], C, 9.0)
            cmin = C.min(1)
            soft = np.clip(self.clr_soft - C, 0, None).sum(1) * ds
            # persons
            if len(P_pts):
                st = s0 + v * self.tt
                Wt = path.point(np.repeat(st[None], len(O), 0), L)  # (no, nt, 2)
                D = np.hypot(Wt[None, ..., 0] - PX[:, None], Wt[None, ..., 1] - PY[:, None]) - GR[:, None]   # (np, no, nt)
                pmin = D.min(2).min(0)
                psoft = np.clip(self.p_soft - D.min(2), 0, None).sum(0)
            else:
                pmin = np.full(len(O), 99.0); psoft = np.zeros(len(O))
            res.append((v, cmin, soft, pmin, psoft))
        best = None
        movers = len(P_pts) and bool((np.hypot(P_pts[:, 2], P_pts[:, 3]) > 0.3).any())
        rungs = [(self.sep, self.c_req, False)]
        if movers:                       # waiting only helps when someone is moving (a crosser / walker clears)
            rungs.append((self.sep, self.c_req, True))
        rungs += [(self.sep_min, self.c_req, False), (self.sep_min, self.c_min, False), (self.sep_last, self.c_last, False), (self.sep_min, self.c_min, True)]
        for sep, creq, allow_hover in rungs:
            for v, cmin, soft, pmin, psoft in res:
                if (v == 0) != allow_hover:
                    continue
                if sep == self.sep_last and creq == self.c_last and v > 0.5:
                    continue
                ok = (cmin >= (self.c_min if v == 0 else creq)) & (pmin >= sep)
                if not ok.any():
                    continue
                cost = (self.w_off * np.abs(self.offsets - self.o_pref) + self.w_chg * np.abs(self.offsets - self.o_prev)
                        + self.w_v * (self.V - v) + self.w_clr * soft + self.w_p * psoft * (v / self.V + 0.2))
                cost = np.where(ok, cost, np.inf)
                j = int(cost.argmin())
                if best is None or cost[j] < best[0]:
                    best = (cost[j], float(self.offsets[j]), float(v), sep, creq)
            if best is not None:
                break
        if best is None:     # nothing feasible: hover at the offset with the largest person distance (static ok)
            v, cmin, soft, pmin, psoft = res[-1]
            sc = np.where(cmin >= self.c_min * 0.5, pmin, -1e9 + cmin)
            j = int(sc.argmax())
            best = (np.inf, float(self.offsets[j]), 0.0, 0.0, 0.0)
        _, o, v, sep_used, creq_used = best
        self.hold_t = self.hold_t + 0.1 if v == 0 else 0.0
        self.o_prev, self.v_plan = o, v
        self.dbg = dict(s0=s0, l0=l0, o=o, v=v, sep=sep_used, creq=creq_used)
        return o, v

    def control(self, pose, vel, path, o, v):
        """pure pursuit on the offset path + lateral velocity on the offset error."""
        x, y, yaw = pose
        s0, l0, h = path.frame(x, y)
        tgt = path.point(np.array(s0 + self.Ld), np.array(o))
        a = math.atan2(tgt[1] - y, tgt[0] - x) - yaw
        a = (a + math.pi) % (2 * math.pi) - math.pi
        om = 2 * max(v, 1.0) * math.sin(a) / self.Ld
        om = max(-3.0, min(3.0, om))
        # lateral error expressed in the body frame
        el = o - l0
        hb = h - yaw
        vlat = self.k_lat * el * math.cos(hb)
        vlat = max(-self.vmax_lat, min(self.vmax_lat, vlat))
        return v, vlat, om
