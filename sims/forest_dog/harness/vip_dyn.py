"""Dynamic obstacles on the forest_ground_v2 trail (forest-dynamic study).

Two agent types, placed per (trail, rep) and identical across arms:

  pcross  a pedestrian (Isaac People character, walk clip) crosses the trail at arclength s_c, perpendicular to the
          centreline, from up to 3 m off it to up to 3 m past it (both ends trimmed where vegetation leaves a person
          less than 0.30 m, at least 1 m off the centreline, as forest2's crossers). The pedestrian does not yield.
  bcross  a ball of radius rb rolls across the trail at constant speed vb, from up to 4 m off the centreline to up to
          4 m past it (trimmed the same way).
  bstop   a ball rolls in from the side at vb, decelerates uniformly over its last 1 m and comes to rest in the trail
          at lateral offset l_stop; it then stays there.

Triggers are on the robot's own progress s along the centreline and its commanded speed v (the arm's speed), so every
arm meets the same encounter geometry in time:
  pcross / bcross: the agent reaches the centreline tau s before the robot would reach s_c at speed v
                   (tau ~ U(tau_lo, tau_hi); tau = 0 is a collision course with the robot's centre);
                   fires when s_c - s <= v * (T + tau), T = the agent's travel time to the centreline.
  bstop:           the ball comes to rest when the robot, at speed v, would be D m before s_c (D ~ U(d_lo, d_hi));
                   fires when s_c - s <= v * T + D.
Each agent fires once per env.

Detection is left to the stack: pedestrians are rendered people (YOLO safety layer, depth, CLIPSeg), balls are
rendered spheres (depth and CLIPSeg only; the YOLO layer detects persons only).

Collision and near-miss: the Go1 footprint is a rectangle of half extents (0.33, 0.15) m about the trunk centre,
aligned with the trunk yaw (body 0.645 x 0.28 m). Clearance = distance from the agent's centre to the rectangle minus
the agent's radius (person 0.25 m, ball rb). A collision is clearance < 0. Collisions with dynamic agents are logged
and do not end the episode (the agents are kinematic and pass through the robot); the analysis counts an episode as a
success only if it reaches the goal with no collision.

Spec (JSON, --dyn):
  {"kinds": ["pcross", "pcross", "bcross", "bstop"], "s_min": 8.0, "end_margin": 5.0,
   "ped_speeds": [1.0, 1.4, 1.8], "ball_speeds": [1.5, 2.5], "stop_speed": 1.5, "rb": 0.2,
   "tau": [0.0, 2.0], "stop_d": [2.0, 4.0], "stop_lat": [-0.3, 0.3], "ped_half": 3.0, "ball_half": 4.0}
"""
import math
import random

import numpy as np

import people_f2 as PF
from fg2 import people_v2 as PV

FOOT_HALF = (0.33, 0.15)
PERSON_R = 0.25
DEFAULTS = dict(kinds=["pcross", "pcross", "bcross", "bstop"], s_min=8.0, end_margin=5.0,
                ped_speeds=[1.0, 1.4, 1.8], ball_speeds=[1.5, 2.5], stop_speed=1.5, rb=0.2, tau=[0.0, 2.0],
                stop_d=[2.0, 4.0], stop_lat=[-0.3, 0.3], ped_half=3.0, ball_half=4.0, dec_len=1.0,
                ball_color=[0.85, 0.32, 0.06])


def foot_clear(px, py, yaw, ax, ay, r):
    """clearance (m) from agents at (ax, ay) (arrays) of radius r to the robot footprint at (px, py, yaw)."""
    c, s = math.cos(yaw), math.sin(yaw)
    dx, dy = np.asarray(ax) - px, np.asarray(ay) - py
    xb, yb = c * dx + s * dy, -s * dx + c * dy
    ex = np.maximum(np.abs(xb) - FOOT_HALF[0], 0.0); ey = np.maximum(np.abs(yb) - FOOT_HALF[1], 0.0)
    return np.hypot(ex, ey) - r


def _trim(c, u, half, clear_fn, need=0.30, step=0.25, min_off=1.0):
    """ends of the line c +- half * u, each pulled in from half to where every point between it and c has clearance
    >= need (at least min_off from c)."""
    ends = []
    for sgn in (-1, 1):
        r = 0.0
        while r + step <= half and clear_fn(*(c + sgn * (r + step) * u)) >= need:
            r += step
        ends.append(c + sgn * max(r, min_off) * u)
    return ends


class Agent:
    pass


def place_dynamic(polyline, seed, clear_fn, spec):
    """-> list of Agent (kind, s_c, path a -> b, speed, timing); pedestrians also carry a people_f2.Person."""
    S = dict(DEFAULTS, **spec)
    rng = random.Random(seed)
    p = np.asarray(polyline, float)
    L = float(np.sum(np.linalg.norm(np.diff(p, axis=0), axis=1)))
    if S.get("goal_len", 0) and S["goal_len"] > 0:       # task = first goal_len m of the trail (vipcl --goal_len)
        L = min(L, float(S["goal_len"]))
    kinds = list(S["kinds"]); rng.shuffle(kinds)
    n = len(kinds); span = (L - S["end_margin"]) - S["s_min"]
    out = []
    for i, k in enumerate(kinds):
        s = S["s_min"] + span * (i + 0.5 + rng.uniform(-0.2, 0.2)) / n
        c, t, nrm = PF._point_at(p, s)
        side = 1.0 if rng.random() < 0.5 else -1.0          # +1: starts on the left of the trail direction
        A = Agent(); A.kind, A.s_c, A.side, A.idx = k, float(s), side, i
        if k in ("pcross", "bcross"):
            half = S["ped_half"] if k == "pcross" else S["ball_half"]
            u = -side * nrm                                   # walking / rolling direction: from the start side across
            e0, e1 = _trim(c, u, half, clear_fn)
            A.a, A.b = e0, e1
            A.speed = float(rng.choice(S["ped_speeds"] if k == "pcross" else S["ball_speeds"]))
            A.tau = rng.uniform(*S["tau"])
            A.d_c = float(np.linalg.norm(c - e0))            # distance to the centreline crossing
            A.T = A.d_c / A.speed
            A.radius = PERSON_R if k == "pcross" else float(S["rb"])
        else:                                                 # bstop: rest point in the trail
            u = -side * nrm
            lat = rng.uniform(*S["stop_lat"])
            rest = c + lat * nrm
            e0, _ = _trim(c, u, S["ball_half"], clear_fn)     # start point on the start side (trimmed)
            A.a = e0
            A.b = rest
            A.speed = float(S["stop_speed"]); A.dec = float(S["dec_len"])
            A.lat = lat
            A.D = rng.uniform(*S["stop_d"])
            Ltot = float(np.linalg.norm(A.b - A.a))
            A.dec = min(A.dec, Ltot)
            A.T = (Ltot - A.dec) / A.speed + 2.0 * A.dec / A.speed
            A.radius = float(S["rb"])
        A.L = float(np.linalg.norm(A.b - A.a))
        if k == "pcross":
            usd = rng.choice(PF.ISAAC_CHARACTERS)
            P = PF.Person("walk", usd, PF.WALK_ANIM, role="dcross", path=[tuple(A.a), tuple(A.b)], speed=A.speed, t0=0.0)
            P.t_go = 1e9; P.dyn = A; P.s_slot = s; P.gap = A.tau; P.clear = None
            A.person = P
        out.append(A)
    return out, S


class DynPeopleSim(PV.PeopleSim):
    """PeopleSim with dynamic pedestrians (Person.dyn set): each walks its line once from its per-env fire time,
    at constant speed, and never yields. Other people keep forest_ground_v2's yield rule."""

    def __init__(self, people, N, clear_fn):
        super().__init__(people, N, clear_fn)
        self.tgo = np.full((N, len(people)), np.inf)

    def step(self, t, dt, rxy, ryaw, live=None):
        dyn = [j for j, p in enumerate(self.ppl) if getattr(p, "dyn", None) is not None]
        if len(dyn) < len(self.ppl):
            # base rule for the others: hide dyn people from it by stepping it with their state saved and restored
            sv = (self.u[:, dyn].copy(), self.e[:, dyn].copy(), self.D[:, dyn].copy(), self.mv[:, dyn].copy())
            super().step(t, dt, rxy, ryaw, live)
            self.u[:, dyn], self.e[:, dyn], self.D[:, dyn], self.mv[:, dyn] = sv
        for j in dyn:
            g = self.geo[j]; p = self.ppl[j]
            go = np.isfinite(self.tgo[:, j]) & (t >= self.tgo[:, j])
            if live is not None:
                go &= np.asarray(live, bool)
            adv = np.where(go, np.minimum(p.speed * dt, g["L"] - self.u[:, j]), 0.0)
            self.u[:, j] += adv; self.mv[:, j] += adv
            self.walking[:, j] = go & (self.u[:, j] < g["L"] - 1e-9)
        self._update_xy()


class Dyn:
    """per-env triggers, ball kinematics, ball rendering, clearance / collision bookkeeping."""

    def __init__(self, agents, S, N, people, PS, vcmd, ground_fn):
        self.ag, self.S, self.N = agents, S, N
        self.people, self.PS = people, PS
        self.v = np.asarray(vcmd, float)
        self.gz = ground_fn
        self.fired = np.zeros((N, len(agents)), bool); self.t_fire = np.full((N, len(agents)), np.nan)
        self.s_fire = np.full((N, len(agents)), np.nan)
        self.pj = {a.idx: people.index(a.person) for a in agents if a.kind == "pcross"}
        self.balls = [a for a in agents if a.kind in ("bcross", "bstop")]
        self.bxy = np.zeros((N, len(self.balls), 2))
        for b, a in enumerate(self.balls):
            self.bxy[:, b] = a.a
        self.minc = np.full((N, len(agents)), np.inf); self.t_minc = np.full((N, len(agents)), np.nan)
        self.v_minc = np.full((N, len(agents)), np.nan)
        self.coll = np.zeros((N, len(agents)), bool); self.t_coll = np.full((N, len(agents)), np.nan)
        self.coll_s = np.zeros((N, len(agents)))
        nA = len(agents)
        self.t_vis = np.full((N, nA), np.nan)      # first camera frame at / after the fire time with the agent visible
        self.npts_vis = np.zeros((N, nA), int)     # visible sample points in that frame
        self.vis_pre = np.zeros((N, nA), bool)     # visible in some frame before the fire time
        self.t_corr = np.full((N, nA), np.nan)     # first time after fire with the agent centre in the corridor ahead
        self.prims = None

    # ---- triggers (call at the control rate with the robot's progress s (N,))
    def trigger(self, t, s, live):
        for j, a in enumerate(self.ag):
            lead = self.v * (a.T + a.tau) if a.kind != "bstop" else self.v * a.T + a.D
            f = (~self.fired[:, j]) & np.asarray(live, bool) & (a.s_c - np.asarray(s) <= lead)
            if f.any():
                self.fired[f, j] = True; self.t_fire[f, j] = t; self.s_fire[f, j] = np.asarray(s)[f]
                if a.kind == "pcross":
                    self.PS.tgo[f, self.pj[j]] = t

    # ---- ball kinematics
    def step(self, t):
        for b, a in enumerate(self.balls):
            j = self.ag.index(a)
            tau = np.where(self.fired[:, j], t - self.t_fire[:, j], 0.0)
            tau = np.nan_to_num(tau)
            if a.kind == "bcross":
                d = np.minimum(a.speed * tau, a.L)
            else:
                t1 = (a.L - a.dec) / a.speed; dec = a.speed ** 2 / (2 * a.dec) if a.dec > 0 else 1e9
                tt = np.clip(tau - t1, 0.0, a.speed / dec)
                d = np.where(tau <= t1, a.speed * tau, (a.L - a.dec) + a.speed * tt - 0.5 * dec * tt ** 2)
                d = np.minimum(d, a.L)
            u = (a.b - a.a) / max(a.L, 1e-9)
            self.bxy[:, b] = a.a[None] + d[:, None] * u[None]

    def agent_xy(self, j):
        a = self.ag[j]
        if a.kind == "pcross":
            return self.PS.xy()[:, self.pj[j]]
        return self.bxy[:, self.balls.index(a)]

    # ---- clearance / collisions (call at the control rate)
    def check(self, t, dt, pxy, yaw, vx, live):
        for j, a in enumerate(self.ag):
            xy = self.agent_xy(j)
            for i in np.nonzero(np.asarray(live, bool))[0]:
                c = float(foot_clear(pxy[i, 0], pxy[i, 1], yaw[i], xy[i, 0], xy[i, 1], a.radius))
                if c < self.minc[i, j]:
                    self.minc[i, j] = c; self.t_minc[i, j] = t; self.v_minc[i, j] = float(vx[i])
                if c < 0:
                    if not self.coll[i, j]:
                        self.coll[i, j] = True; self.t_coll[i, j] = t
                    self.coll_s[i, j] += dt

    # ---- visibility from the rendered GT z-depth (call at the camera rate)
    def _samples(self, a, xy, cam):
        """sample points (n, 3) on the agent's surface facing the camera (env-local world)."""
        d = np.asarray(cam[:2]) - xy; d = d / max(np.linalg.norm(d), 1e-6)
        gz = float(np.asarray(self.gz(np.array([xy[0]]), np.array([xy[1]]))).ravel()[0])
        if a.kind == "pcross":
            hs = np.arange(0.1, 1.71, 0.2); c = xy + 0.8 * a.radius * d
            return np.stack([np.full_like(hs, c[0]), np.full_like(hs, c[1]), gz + hs], 1)
        r = a.radius; c = xy + 0.8 * r * d; nrm = np.array([-d[1], d[0]])
        pts = [(0, 0), (0.5, 0), (-0.5, 0), (0, 0.5), (0, -0.5)]
        return np.array([[c[0] + u * r * nrm[0], c[1] + u * r * nrm[1], gz + r + w * r] for u, w in pts])

    def need_vis(self, live):
        """envs with an agent still to be checked (fired and not yet seen, or not fired and not yet seen before)"""
        todo = np.isnan(self.t_vis) & (self.fired | ~self.vis_pre)
        return [int(i) for i in np.nonzero(np.asarray(live, bool) & todo.any(1))[0]]

    def visibility(self, t, envs, depth, K, cpos, cR, need=2, tol=0.25, rmax=15.0):
        """envs: env ids; depth (n, H, W) GT z-depth numpy; K 3x3; cpos (n, 3) camera positions; cR (n, 3, 3) camera
        world-convention frame (x fwd, y left, z up) -> world. A sample point is visible when it projects into the
        image within rmax and the GT depth there is not more than tol in front of it (unoccluded). The agent is visible
        when >= need of its sample points are (pedestrian 9 points from 0.1 to 1.7 m height, ball 5 points)."""
        H, W = depth.shape[1:]
        fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
        for jj, i in enumerate(envs):
            for j, a in enumerate(self.ag):
                if not np.isnan(self.t_vis[i, j]) or (not self.fired[i, j] and self.vis_pre[i, j]):
                    continue
                xy = self.agent_xy(j)[i]
                P = self._samples(a, xy, cpos[jj])
                q = (P - cpos[jj]) @ cR[jj]                    # camera frame: x fwd, y left, z up
                x = q[:, 0]; ok = (x > 0.1) & (x < rmax)
                u = np.round(cx - fx * q[:, 1] / np.maximum(x, 1e-6)).astype(int)
                v = np.round(cy - fy * q[:, 2] / np.maximum(x, 1e-6)).astype(int)
                ok &= (u >= 0) & (u < W) & (v >= 0) & (v < H)
                nv = 0
                for k in np.nonzero(ok)[0]:
                    dz = depth[jj, v[k], u[k]]
                    if not np.isfinite(dz) or dz <= 0 or dz > x[k] - tol:
                        nv += 1
                if nv >= need:
                    if self.fired[i, j]:
                        self.t_vis[i, j] = t; self.npts_vis[i, j] = nv
                    else:
                        self.vis_pre[i, j] = True

    def corridor(self, t, pxy, yaw, live, half=0.45, xmax=6.0):
        for j, a in enumerate(self.ag):
            xy = self.agent_xy(j)
            for i in np.nonzero(np.asarray(live, bool) & self.fired[:, j] & np.isnan(self.t_corr[:, j]))[0]:
                c, s_ = math.cos(yaw[i]), math.sin(yaw[i]); dx, dy = xy[i] - pxy[i]
                xb, yb = c * dx + s_ * dy, -s_ * dx + c * dy
                if 0.0 < xb < xmax and abs(yb) < half + a.radius:
                    self.t_corr[i, j] = t

    # ---- rendering of the balls (after the scene exists)
    def build_render(self, stage, env_paths):
        from pxr import Gf, UsdGeom, UsdShade
        from fpr.usd_build import omnipbr
        if not self.balls:
            return
        mat = omnipbr(stage, "/World/dynBallMat", color=tuple(self.S["ball_color"]), rough_const=0.45)
        self.prims = []
        for e, ep in enumerate(env_paths):
            row = []
            for b, a in enumerate(self.balls):
                sp = UsdGeom.Sphere.Define(stage, f"{ep}/dynball_{b:02d}")
                sp.CreateRadiusAttr(a.radius)
                sp.CreateExtentAttr([Gf.Vec3f(-a.radius, -a.radius, -a.radius), Gf.Vec3f(a.radius, a.radius, a.radius)])
                ops = {o.GetOpName(): o for o in sp.GetOrderedXformOps()}      # Isaac's stage listener may add it already
                op = ops["xformOp:translate"] if "xformOp:translate" in ops else sp.AddTranslateOp()
                UsdShade.MaterialBindingAPI.Apply(sp.GetPrim()).Bind(mat)
                row.append((op, a.radius))
            self.prims.append(row)
        self.render()

    def render(self):
        if not self.prims:
            return
        from pxr import Gf
        for e, row in enumerate(self.prims):
            for b, (op, r) in enumerate(row):
                x, y = float(self.bxy[e, b, 0]), float(self.bxy[e, b, 1])
                z = float(np.asarray(self.gz(np.array([x]), np.array([y]))).ravel()[0]) + r
                op.Set(Gf.Vec3d(x, y, z))

    def describe(self):
        out = []
        for a in self.ag:
            d = dict(kind=a.kind, idx=a.idx, s_c=round(a.s_c, 2), side=a.side, speed=a.speed, T=round(a.T, 3),
                     L=round(a.L, 2), radius=a.radius, a=[round(float(v), 2) for v in a.a], b=[round(float(v), 2) for v in a.b])
            if a.kind == "bstop":
                d.update(D=round(a.D, 3), lat=round(a.lat, 3))
            else:
                d.update(tau=round(a.tau, 3), d_c=round(a.d_c, 2))
            out.append(d)
        return out

    def summary(self, i):
        f = lambda x: None if not np.isfinite(x) else round(float(x), 3)
        return [dict(fired=bool(self.fired[i, j]), t_fire=f(self.t_fire[i, j]), s_fire=f(self.s_fire[i, j]),
                     min_clear=f(self.minc[i, j]), t_min=f(self.t_minc[i, j]), v_at_min=f(self.v_minc[i, j]),
                     coll=bool(self.coll[i, j]), t_coll=f(self.t_coll[i, j]), coll_s=round(float(self.coll_s[i, j]), 3),
                     t_vis=f(self.t_vis[i, j]), npts_vis=int(self.npts_vis[i, j]), vis_pre=bool(self.vis_pre[i, j]),
                     t_corr=f(self.t_corr[i, j]), t_conf_nom=f(self.t_fire[i, j] + self.ag[j].T + (self.ag[j].tau if self.ag[j].kind != "bstop" else self.ag[j].D / max(self.v[i], 1e-6))))
                for j in range(len(self.ag))]
