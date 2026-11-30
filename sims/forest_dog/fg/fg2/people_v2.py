"""forest_ground_v2 people: forest2's placement (same kinds, density and random stream) timed for a ground robot of
nominal speed V, plus a deterministic yield rule. See PREDECLARE.md section 1A.

place_people_v2(polyline, seed, V, clear_fn)  -> [Person] (people_f2.Person; t_go set from V)
PeopleSim(people, N, clear_fn)                 -> per-env state; step(t, dt, robot_xy (N,2), robot_yaw (N,)) at 50 Hz;
                                                  xy() (N, P, 2), heading() (N, P), moved() (N, P) metres moved
"""
import math, os, random, sys
import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import people_f2 as PF                                     # verbatim copy of forest2/people.py (md5 b8983a1a...)

from .common import (CROSS_GAP, ONCOMING_GAP, PERSON_AHEAD_HALT, PERSON_AHEAD_SIDE, PERSON_C, PERSON_NEED,
                     RETURN_SPEED, SIDE_SPEED, STAND_AHEAD)


def _place_v2(polyline, seed, V, n_stand=2, n_along=1, n_cross=1, s_min=6.0, end_margin=3.0, on_trail_halfwidth=0.5,
              speed=(0.8, 1.5)):
    """forest2 people._place_people with drone_speed = V (identical random stream and draw order); the two timing
    draws are re-mapped: crosser u ~ U(1, 3) -> gap d = CROSS_GAP[0] + (u - 1) m; oncoming u ~ U(3, 5) -> gap
    g = ONCOMING_GAP[0] + (u - 3) m. The crosser's time is finalised after trimming (place_people_v2)."""
    rng = random.Random(seed)
    p = np.asarray(polyline, float)
    L = float(np.sum(np.linalg.norm(np.diff(p, axis=0), axis=1)))
    kinds = ["stand"] * n_stand + ["along"] * n_along + ["cross"] * n_cross
    rng.shuffle(kinds)
    n = len(kinds)
    span = (L - end_margin) - s_min
    out = []
    for i, k in enumerate(kinds):
        s = s_min + span * (i + 0.5 + rng.uniform(-0.25, 0.25)) / n
        c, t, nrm = PF._point_at(p, s)
        usd = rng.choice(PF.ISAAC_CHARACTERS)
        if k == "stand":
            lat = rng.uniform(-on_trail_halfwidth, on_trail_halfwidth)
            xy = c + lat * nrm
            ps = PF.Person("stand", usd, rng.choice(PF.IDLE_ANIMS), role="stand", xy=(float(xy[0]), float(xy[1])),
                           yaw=rng.uniform(-math.pi, math.pi))
        elif k == "along":
            lat = rng.uniform(-0.4, 0.4)
            a = c + lat * nrm; b = a + 6.0 * t
            ps = PF.Person("walk", usd, PF.WALK_ANIM, role="along", path=[tuple(b), tuple(a)], speed=rng.uniform(*speed),
                           t0=rng.uniform(0, 10))
            u = rng.uniform(3.0, 5.0)
            g = ONCOMING_GAP[0] + (u - 3.0) * (ONCOMING_GAP[1] - ONCOMING_GAP[0]) / 2.0
            ps.t_go = max(0.0, (s + 6.0 - g) / V)
            ps.gap = g
        else:
            a = c - 3.0 * nrm; b = c + 3.0 * nrm
            if rng.random() < 0.5:
                a, b = b, a
            ps = PF.Person("walk", usd, PF.WALK_ANIM, role="cross", path=[tuple(a), tuple(b)], speed=rng.uniform(*speed),
                           t0=rng.uniform(0, 10))
            u = rng.uniform(1.0, 3.0)
            ps.gap = CROSS_GAP[0] + (u - 1.0) * (CROSS_GAP[1] - CROSS_GAP[0]) / 2.0
            ps.s_cross = s; ps.centre = (float(c[0]), float(c[1]))
            ps.t_go = 0.0
        ps.s_slot = s
        out.append(ps)
    return out


def _time_cross(p, V):
    """crosser reaches its centre point at t_c = (s - gap) / V (after trimming its line)."""
    a = np.asarray(p.path[0], float)
    t_c = (p.s_cross - p.gap) / V
    p.t_go = t_c - float(np.linalg.norm(np.asarray(p.centre) - a)) / max(p.speed, 1e-6)


def place_people_v2(polyline, seed, V, clear_fn, tries=60):
    """forest2 place_people (obstacle-free redraw, crosser trimming) with v2 timing; clear_fn(x, y) -> person clearance."""
    best = None
    for k in range(tries):
        ppl = _place_v2(polyline, seed if k == 0 else seed * 1000 + k, V)
        for p in ppl:
            if p.role == "cross":
                PF._trim_cross(p, clear_fn, None)
                _time_cross(p, V)
        worst = min(PF._min_clear(p, clear_fn) for p in ppl)
        if best is None or worst > best[0]:
            best = (worst, ppl)
        if worst >= PERSON_NEED:
            break
    for p in best[1]:
        p.clear = PF._min_clear(p, clear_fn)
    return best[1]


class PeopleSim:
    """per-env people with the yield rule. Walkers: u = distance along the walking line, e = side offset (left +).
    Standing people (and walkers before t_go / after their line ends): displacement D from their spot."""

    def __init__(self, people, N, clear_fn):
        self.ppl, self.N, self.P = people, N, len(people)
        self.clear = clear_fn
        P = self.P
        self.u = np.zeros((N, P)); self.e = np.zeros((N, P)); self.D = np.zeros((N, P, 2))
        self.mv = np.zeros((N, P)); self.walking = np.zeros((N, P), bool)
        self.halt_t = np.zeros((N, P)); self.side_t = np.zeros((N, P))
        self.geo = []
        for p in people:
            if p.kind == "walk":
                a, b = np.asarray(p.path[0], float), np.asarray(p.path[1], float)
                L = float(np.linalg.norm(b - a)); f = (b - a) / max(L, 1e-9)
                self.geo.append(dict(a=a, f=f, n=np.array([-f[1], f[0]]), L=L, base=a.copy()))
            else:
                self.geo.append(dict(base=np.asarray(p.xy, float), yaw=p.yaw))
        self._xy = np.zeros((N, P, 2)); self._hd = np.zeros((N, P))
        self._update_xy()

    def _update_xy(self):
        for j, (p, g) in enumerate(zip(self.ppl, self.geo)):
            if p.kind == "walk":
                self._xy[:, j] = g["a"][None] + self.u[:, j, None] * g["f"][None] + self.e[:, j, None] * g["n"][None] + self.D[:, j]
                self._hd[:, j] = math.atan2(g["f"][1], g["f"][0])
            else:
                self._xy[:, j] = g["base"][None] + self.D[:, j]
                self._hd[:, j] = g["yaw"]

    def xy(self):
        return self._xy

    def heading(self):
        return self._hd

    def moved(self):
        return self.mv

    def _ok(self, q):
        return float(self.clear(q[0], q[1])) >= PERSON_NEED

    def step(self, t, dt, rxy, ryaw, live=None):
        rxy = np.asarray(rxy, float); ryaw = np.asarray(ryaw, float)
        for i in range(self.N):
            if live is not None and not live[i]:
                continue
            for j, (p, g) in enumerate(zip(self.ppl, self.geo)):
                pos = self._xy[i, j]
                walking = p.kind == "walk" and t >= p.t_go and self.u[i, j] < g["L"] - 1e-9
                self.walking[i, j] = walking
                if walking:
                    rel = rxy[i] - pos
                    a = float(rel @ g["f"]); c = float(rel @ g["n"])
                    conflict = 0.0 < a < PERSON_AHEAD_SIDE and abs(c) < PERSON_C
                    if conflict:
                        sgn = 1.0 if c >= 0 else -1.0                  # robot on the left (or dead ahead) -> step right
                        step = min(SIDE_SPEED * dt, PERSON_C - abs(c))
                        q = pos - sgn * step * g["n"]
                        if step > 0 and self._ok(q):
                            self.e[i, j] -= sgn * step; self.mv[i, j] += step; self.side_t[i, j] += dt
                        if a < PERSON_AHEAD_HALT:
                            self.halt_t[i, j] += dt
                            continue                                    # does not advance along its line
                    elif abs(self.e[i, j]) > 1e-6 and (a < -1.0 or np.hypot(*rel) > 3.0):
                        back = min(RETURN_SPEED * dt, abs(self.e[i, j]))
                        q = pos - math.copysign(back, self.e[i, j]) * g["n"]
                        if self._ok(q):
                            self.e[i, j] -= math.copysign(back, self.e[i, j]); self.mv[i, j] += back
                    if True:                                            # 1.5 <= a < 2.5 in conflict: steps aside and walks on
                        adv = min(p.speed * dt, g["L"] - self.u[i, j])
                        self.u[i, j] += adv; self.mv[i, j] += adv
                else:
                    # standing (incl. a walker waiting for t_go or at the end of its line): robot-frame corridor test
                    h = ryaw[i]; fr = np.array([math.cos(h), math.sin(h)]); nr = np.array([-fr[1], fr[0]])
                    rel = pos - rxy[i]
                    ar = float(rel @ fr); cr = float(rel @ nr)
                    if 0.0 < ar < STAND_AHEAD and abs(cr) < PERSON_C:
                        sgn = 1.0 if cr > 0 else -1.0                   # person left of the robot's line -> further left
                        if cr == 0.0:
                            sgn = -1.0                                  # dead ahead: to the robot's right
                        step = min(SIDE_SPEED * dt, PERSON_C - abs(cr))
                        q = pos + sgn * step * nr
                        if step > 0 and self._ok(q):
                            self.D[i, j] += sgn * step * nr; self.mv[i, j] += step; self.side_t[i, j] += dt
                        else:
                            self.halt_t[i, j] += dt
            # positions of env i
        self._update_xy()


def describe(people):
    out = []
    for p in people:
        d = dict(role=p.role, kind=p.kind, speed=round(p.speed, 3), t_go=None if p.t_go is None else round(p.t_go, 2),
                 s=round(getattr(p, "s_slot", float("nan")), 2), gap=round(getattr(p, "gap", float("nan")), 2),
                 clear=None if p.clear is None else round(p.clear, 3))
        if p.kind == "walk":
            d["path"] = [[round(v, 3) for v in q] for q in p.path]
        else:
            d["xy"] = [round(v, 3) for v in p.xy]
        out.append(d)
    return out
