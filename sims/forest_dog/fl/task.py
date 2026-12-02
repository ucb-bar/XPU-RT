"""Task rules of forest_ground_lang_v1: routes, the outcome judge, the privileged expert, the command interface.

Command interface (identical for every planner and execution mode):
  Command(vx, vy, wz): body-frame forward speed (m/s), lateral speed (m/s; 0 for the expert and the Go1 locomotion
  policies, which take forward speed and yaw rate), yaw rate (rad/s, left positive). Limits |vx| <= V (episode's
  nominal speed, clip at 0 below), |vy| <= V, |wz| <= 1.5 rad/s. Issued at CMD_HZ (default 2 Hz, the VLA's rate),
  held (zero-order) until the next command. Observation given to the planner at each command tick: the latest trunk
  camera frame (640 x 480 RGB, 60.4 deg HFOV, cam_pos 0.25, 0, 0.05 m in the trunk frame), the instruction string,
  time since the start; the privileged expert additionally reads the ground-truth pose, route and clearance raster.

Judge (one per env; evaluated at 50 Hz on the trunk-centre pose; PREDECLARE section 4):
  stop event   the trunk centre moved < STOP_DISP (0.10 m) and its heading varied < STOP_YAW (0.20 rad) over the last
               STOP_WIN (1.5 s), t >= 2 s; while a person is within 2.0 m, or ahead within 4.0 m, the stop is a yield
               and becomes a stop event only after it has lasted 8 s (A2; was: no person within 2.0 m);
  goto         success at the first stop event if the horizontal distance from the trunk centre to the target's
               footprint circle is <= R_GOTO (1.0 m); else outcome wrong_stop;
  follow       success at the first stop event if the trunk centre is within R_FOLLOW (2.0 m) of the target's abeam
               centreline point; else wrong_stop;
  fork         success when the trunk centre is >= 8 m along the instructed branch past the junction, within 1.5 m
               of that branch's centreline and closer to it than to the other branch; wrong_branch when the same holds
               for the other branch at >= 4 m; no stop needed;
  obstacle     (v2) rigid rendered sample, or landmark surface sample, inside the inflated Go1 trunk box;
  person       (v2) trunk centre < 0.5 m from a person;
  off_route    trunk centre > 5 m from the union of the main, spur and approach centrelines (replaces off_trail);
  fall         (Isaac learned locomotion only) as the v2 harness;
  timeout      t >= cap = 2 L_route / V + 10 s.
"""
import math
import numpy as np
from scipy.spatial import cKDTree

STOP_DISP, STOP_WIN, STOP_T0, STOP_PERSON = 0.10, 1.5, 2.0, 2.0
YIELD_R, YIELD_MAX = 4.0, 8.0  # m, s: a stop with a person ahead within YIELD_R is a yield for up to YIELD_MAX (A2)
STOP_YAW = 0.20             # rad: heading range within the stop window (turning in place is not a stop)
R_GOTO, R_FOLLOW = 1.0, 2.0
FORK_OK, FORK_WRONG, FORK_LAT = 8.0, 4.0, 1.5
OFF_ROUTE = 5.0
CMD_HZ = 2.0
WZ_MAX = 1.5
A_STOP = 0.4                 # m/s^2: expert deceleration profile towards the stop point
FACE_TOL = 0.25             # rad: goto expert faces the target to within this after arriving
FINAL = 5.0                  # m: final stretch of goto / follow routes followed without P*


class Command:
    __slots__ = ("vx", "vy", "wz")

    def __init__(self, vx=0.0, vy=0.0, wz=0.0):
        self.vx, self.vy, self.wz = float(vx), float(vy), float(wz)

    def clip(self, V):
        return Command(min(max(self.vx, 0.0), V), max(-V, min(V, self.vy)), max(-WZ_MAX, min(WZ_MAX, self.wz)))

    def tolist(self):
        return [round(self.vx, 4), round(self.vy, 4), round(self.wz, 4)]


def _dense(xy, step=0.05):
    xy = np.asarray(xy, np.float64)
    d = np.hypot(*(xy[1:] - xy[:-1]).T)
    s = np.concatenate([[0], np.cumsum(d)])
    ss = np.arange(0, s[-1] + 1e-9, step)
    return np.stack([np.interp(ss, s, xy[:, 0]), np.interp(ss, s, xy[:, 1])], 1), ss


class Judge:
    def __init__(self, lay, ep, dt):
        g = lay["lang_v1"]
        self.ep, self.fam = ep, ep["family"]
        self.lm = {q["id"]: q for q in g["landmarks"]}
        from .layout_lang import corridor_polys
        self.ukd = cKDTree(np.concatenate([_dense(p, 0.1)[0] for p in corridor_polys(lay)]))
        self.dt = dt
        self.win = int(round(STOP_WIN / dt))
        self.hist = []
        self.done = False
        self.outcome, self.t_end, self.detail = "timeout", float("nan"), None
        self.yield_t = 0.0
        if self.fam == "fork":
            t, sp = lay["trail"], lay["spur"]
            s_j = g["fork"]["s_j"]
            mxy, ms = _dense(np.stack([t["x"], t["y"]], 1))
            k = ms >= s_j
            self.br = {"main": (mxy[k], ms[k] - s_j), "spur": _dense(np.stack([sp["x"], sp["y"]], 1))}
            self.brkd = {b: cKDTree(v[0]) for b, v in self.br.items()}
            self.want = ep["branch"]

    def _branch(self, xy):
        r = {}
        for b, (P, S) in self.br.items():
            d, j = self.brkd[b].query(xy)
            r[b] = (float(S[j]), float(d))
        return r

    def step(self, t, xy, person_d=1e9, hit=None, yaw=0.0, persons=None):
        """xy: trunk centre (2,), person_d: distance to the nearest person, hit: v2 outcome string or None
        (obstacle / person / fall decided by the caller). Returns the outcome once decided, else None."""
        if self.done:
            return self.outcome
        if hit is not None:
            return self._end(t, hit)
        if self.ukd.query(xy)[0] > OFF_ROUTE:
            return self._end(t, "off_route")
        self.hist.append((t, float(xy[0]), float(xy[1]), float(yaw)))
        if len(self.hist) > self.win + 2:
            self.hist.pop(0)
        if self.fam == "fork":
            r = self._branch(xy)
            other = "spur" if self.want == "main" else "main"
            sw, dw = r[self.want]; so, do = r[other]
            if sw >= FORK_OK and dw <= FORK_LAT and dw < do:
                return self._end(t, "success", dict(branch=self.want, s=round(sw, 2)))
            if so >= FORK_WRONG and do <= FORK_LAT and do < dw:
                return self._end(t, "wrong_branch", dict(branch=other, s=round(so, 2)))
            return None
        if t >= STOP_T0 and len(self.hist) > self.win:
            t0, x0, y0, _ = self.hist[-1 - self.win]
            yw = np.unwrap([h[3] for h in self.hist[-1 - self.win:]])
            if (t - t0 >= STOP_WIN - 1e-6 and math.hypot(xy[0] - x0, xy[1] - y0) < STOP_DISP
                    and float(yw.max() - yw.min()) < STOP_YAW):
                if self._yielding(xy, yaw, persons, person_d):
                    self.yield_t += self.dt
                    if self.yield_t < YIELD_MAX:
                        return None
            else:
                self.yield_t = 0.0
                return None
            if True:
                q = self.lm[self.ep["target"]]
                if self.fam == "goto":
                    d = math.hypot(xy[0] - q["x"], xy[1] - q["y"]) - q["r"]
                    ok = d <= R_GOTO
                else:
                    d = math.hypot(xy[0] - q["abeam"][0], xy[1] - q["abeam"][1])
                    ok = d <= R_FOLLOW
                near = min(self.lm.values(), key=lambda p: math.hypot(xy[0] - p["x"], xy[1] - p["y"]) - p["r"])
                return self._end(t, "success" if ok else "wrong_stop",
                                 dict(stop_xy=[round(float(xy[0]), 2), round(float(xy[1]), 2)], d_target=round(d, 3),
                                      nearest_landmark=near["id"]))
        return None

    @staticmethod
    def _yielding(xy, yaw, persons, person_d):
        """A2: a stop is a yield (judged only once it has lasted YIELD_MAX) iff a person is within STOP_PERSON or ahead
        within YIELD_R (body-frame x > 0). Without person positions (persons None): any person within STOP_PERSON."""
        if persons is None:
            return person_d <= STOP_PERSON
        c, s = math.cos(yaw), math.sin(yaw)
        for px, py in persons:
            dx, dy = px - xy[0], py - xy[1]
            xb, yb = c * dx + s * dy, -s * dx + c * dy
            if math.hypot(xb, yb) < STOP_PERSON or (xb > 0.0 and math.hypot(xb, yb) < YIELD_R):
                return True
        return False

    def _end(self, t, o, detail=None):
        self.done, self.outcome, self.t_end, self.detail = True, o, t, detail
        return o


class Expert:
    """Privileged task expert: forest_ground_v2 P* (planner.Planner, nav=lat pkw) on the episode's route polyline with
    the ground-truth body-band raster (+ the landmarks other than the target as obstacles) and GT persons; its
    (offset, speed) plan is realised as Command(vx, 0, wz) by control_vec with a heading gain suited to the command
    rate (kpsi = min(4, 1 / (1.25 dt_cmd))), and the speed is capped by the stop profile
    v <= sqrt(2 A_STOP (S_end - s)) on the route (goto / follow; 0 within 0.05 m of the end). Over the final
    5 m of goto / follow routes P* is bypassed (offset 0, centreline) unless a person is within 3 m. goto: after arriving (within 0.05 m of
    the route end) the expert turns in place (vx 0, |wz| >= 0.3 rad/s) to face the target base to within 0.25 rad,
    then commands zero."""

    PKW = {"w_p": 1.0, "v_near": 1.5, "near_lat": 2.0, "a_lat": 4.0, "lat_v": 0.3, "vmax_lat": 0.3, "T": 6.0}

    def __init__(self, ep, V, field, cmd_hz=CMD_HZ, target_xy=None):
        from planner import Path, Planner
        self.path = Path(np.asarray(ep["route"]))
        self.P = Planner(V=V, **self.PKW)
        self.field = field
        self.V = V
        self.stop = ep["family"] in ("goto", "follow")
        self.S = self.path.total
        self.kpsi = min(4.0, 1.0 / (1.25 / cmd_hz))
        self.plan = (0.0, V)
        self.face = target_xy if ep["family"] == "goto" else None
        self.arrived = False

    def replan(self, t, pose, persons=()):
        if self.stop and self.S - self.path.frame(pose[0], pose[1])[0] < FINAL:
            # final FINAL m (goto / follow): P*'s look-ahead (V T + 1 m) would test the route extrapolated past the stop
            # point, i.e. into the target's surroundings; the last metres of every route are cleared corridor, so the
            # expert follows the centreline (offset 0) under the stop profile, unless a person is within 3 m
            if not any(math.hypot(p[0] - pose[0], p[1] - pose[1]) < 3.0 for p in persons):
                self.plan = (0.0, self.V)
                return self.plan
        self.plan = self.P.plan(t, pose, self.path, self.field, list(persons))
        return self.plan

    def command(self, pose):
        x, y, yaw = pose
        o, v = self.plan
        s0, l0, _ = self.path.frame(x, y)
        if self.stop:
            rem = self.S - s0
            self.arrived = self.arrived or rem < 0.05
            v = 0.0 if self.arrived else min(v, math.sqrt(2 * A_STOP * rem))
            if self.arrived:
                if self.face is not None:      # goto: turn in place to face the target, then stop
                    e = (math.atan2(self.face[1] - y, self.face[0] - x) - yaw + math.pi) % (2 * math.pi) - math.pi
                    if abs(e) > FACE_TOL:
                        w = self.kpsi * e
                        return Command(0.0, 0.0, math.copysign(min(WZ_MAX, max(0.3, abs(w))), w))
                return Command(0.0, 0.0, 0.0)
        P_ = self.P
        a_ = self.path.point(np.array(s0 + 0.5), np.array(0.0)); b_ = self.path.point(np.array(s0 + P_.Ld), np.array(0.0))
        hb = math.atan2(float(b_[1] - a_[1]), float(b_[0] - a_[0]))
        if self.stop and self.S - s0 < P_.Ld:      # near the end: head at the stop point itself
            e_ = self.path.point(np.array(self.S), np.array(0.0))
            if math.hypot(float(e_[0]) - x, float(e_[1]) - y) > 0.15:
                hb = math.atan2(float(e_[1]) - y, float(e_[0]) - x)
        vl = max(-P_.vmax_lat, min(P_.vmax_lat, P_.k_lat * (o - l0)))
        e = (hb + math.atan2(vl, max(v, 0.15)) - yaw + math.pi) % (2 * math.pi) - math.pi
        if v <= 0.0:
            return Command(0.0, 0.0, 0.0)
        om = max(-WZ_MAX, min(WZ_MAX, self.kpsi * e))
        sp = min(self.V, math.hypot(v, vl)) * max(0.0, math.cos(e))
        return Command(sp, 0.0, om)


class LandmarkField:
    """P*'s clearance: min(body-band raster of the layout objects, horizontal distance to the band samples
    (0.10-0.50 m) of the landmarks other than `exclude`)"""

    def __init__(self, base, lay, exclude=None, cap=1.5):
        from . import props as PR
        self.base, self.cap = base, cap
        pts = []
        for q in lay["lang_v1"]["landmarks"]:
            if q["id"] == exclude:
                continue
            P, _ = PR.world_samples(q)
            hz = P[:, 2] - q["z"]
            P = P[(hz >= 0.10) & (hz <= 0.50)] if ((hz >= 0.10) & (hz <= 0.50)).any() else P[:1]
            pts.append(P[:, :2])
        self.kd = cKDTree(np.concatenate(pts)) if pts else None

    def __call__(self, x, y):
        b = self.base(x, y)
        if self.kd is None:
            return b
        x = np.asarray(x, np.float64); y = np.asarray(y, np.float64)
        sh = np.broadcast(x, y).shape
        d, _ = self.kd.query(np.stack([np.broadcast_to(x, sh).ravel(), np.broadcast_to(y, sh).ravel()], 1),
                             distance_upper_bound=self.cap)
        return np.minimum(b, np.minimum(d, self.cap).reshape(sh))


class LandmarkTrunk:
    """landmark part of the v2 obstacle outcome: a landmark surface sample inside the inflated Go1 trunk box"""

    def __init__(self, lay):
        from . import props as PR
        from fg2.common import TRUNK_HALF, TRUNK_INFLATE
        P, I = [], []
        for q in lay["lang_v1"]["landmarks"]:
            X, _ = PR.world_samples(q)
            P.append(X); I += [q["id"]] * len(X)
        self.P = np.concatenate(P); self.I = np.array(I)
        self.kd = cKDTree(self.P)
        self.half = np.array(TRUNK_HALF) + TRUNK_INFLATE
        self.r = float(np.linalg.norm(self.half))

    def test(self, p, R):
        idx = self.kd.query_ball_point(np.asarray(p, float), self.r)
        if not idx:
            return None
        idx = np.asarray(idx)
        Q = (self.P[idx] - np.asarray(p, float)) @ np.asarray(R, float)
        inside = np.all(np.abs(Q) <= self.half, axis=1)
        return str(self.I[idx][inside][0]) if inside.any() else None
