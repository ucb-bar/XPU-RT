"""Scene-agnostic people for trail scenes: placement, analytic motion, and animated Isaac characters.

Pieces (see INTERFACE.md):
- `Person`: one character; `pose(t)` -> (x, y, heading_rad) in the env-local frame, analytic.
- `place_people(polyline, seed, ...)`: standing people on/next to the trail, walkers along the trail
  (oncoming) and walkers crossing it, speeds U(0.8, 1.5) m/s.
- `PeopleTorch`: batched analytic positions for collision checks and the true-state oracle.
- `PeopleRenderer`: spawns Isaac People characters (Isaac Sim 5.1 assets, NVIDIA Omniverse content,
  `People/Characters/*`, walk clip `People/Animations/stand_walk_loop_in_place`, idle clips
  `stand_idle_loop` / `LookAround`) under each env prim, retargets the biped clip onto the character rig
  (retarget.py, copied from the follow stack), and advances the walk clip by distance walked so feet do
  not skate. Uses the in-place clip, so the prim root is the analytic position (no root-motion offset,
  cf. E79).
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass, field

import numpy as np

ISAAC_CHARACTERS = [
    "People/Characters/F_Business_02/F_Business_02.usd",
    "People/Characters/M_Medical_01/M_Medical_01.usd",
    "People/Characters/male_adult_construction_05_new/male_adult_construction_05_new.usd",
    "People/Characters/female_adult_police_02/female_adult_police_02.usd",
    "People/Characters/male_adult_police_04/male_adult_police_04.usd",
    "People/Characters/F_Medical_01/F_Medical_01.usd",
]
WALK_ANIM = "People/Animations/stand_walk_loop_in_place.skelanim.usd"
# forest2: LookAround retargets to a T-pose (posed-skeleton audit: hand span 1.42 m vs 0.31 m for stand_idle_loop);
# it was the far-off T-posed figure. Standing people use stand_idle_loop only.
IDLE_ANIMS = ["People/Animations/stand_idle_loop.skelanim.usd"]
BIPED_RIG = "People/Characters/biped_demo/biped_demo_meters.usd"
CHARACTER_YAW = math.pi / 2  # characters face -y at zero yaw (follow stack convention)
STANCE_FRACTION = 0.6
PERSON_RADIUS = 0.25          # m, body cylinder used for clearance
PERSON_HEIGHT = 1.75          # m


@dataclass
class Person:
    kind: str                    # "stand" | "walk"
    usd: str
    anim: str
    path: list = field(default_factory=list)   # [(x, y)] polyline, walked back and forth (ping-pong)
    speed: float = 0.0
    t0: float = 0.0              # phase offset (s)
    xy: tuple = (0.0, 0.0)       # standing position
    yaw: float = 0.0             # standing heading (rad)
    role: str = ""               # "stand" | "along" | "cross"
    clear: float = None          # forest2: min clearance (m) of position/path from obstacles at body height
    t_go: float = None           # walk the path once starting at t_go (then stand at its end); None = ping-pong

    def _plen(self):
        p = np.asarray(self.path, float)
        return np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]

    def pose(self, t: float):
        if self.kind == "stand" or self.speed <= 0 or len(self.path) < 2:
            return self.xy[0], self.xy[1], self.yaw
        p = np.asarray(self.path, float); c = self._plen(); L = c[-1]
        if self.t_go is not None:
            s = min(max(self.speed * (t - self.t_go), 0.0), L)
            k = min(int(np.searchsorted(c, s, side="right")) - 1, len(p) - 2)
            f = (s - c[k]) / max(c[k + 1] - c[k], 1e-9)
            x, y = p[k] + f * (p[k + 1] - p[k]); d = p[k + 1] - p[k]
            return float(x), float(y), math.atan2(d[1], d[0])
        s = (self.speed * (t + self.t0)) % (2 * L)
        fwd = s <= L
        s = s if fwd else 2 * L - s
        k = min(int(np.searchsorted(c, s, side="right")) - 1, len(p) - 2)
        f = (s - c[k]) / max(c[k + 1] - c[k], 1e-9)
        x, y = p[k] + f * (p[k + 1] - p[k])
        d = p[k + 1] - p[k] if fwd else p[k] - p[k + 1]
        return float(x), float(y), math.atan2(d[1], d[0])

    def distance_walked(self, t):
        if self.t_go is not None:
            L = self._plen()[-1]
            return min(max(self.speed * (t - self.t_go), 0.0), L)
        return self.speed * (t + self.t0)


def _point_at(poly, s):
    p = np.asarray(poly, float)
    c = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    s = min(max(s, 0.0), c[-1] - 1e-6)
    k = int(np.searchsorted(c, s, side="right")) - 1
    d = p[k + 1] - p[k]; f = (s - c[k]) / np.linalg.norm(d)
    t = d / np.linalg.norm(d)
    return p[k] + f * d, t, np.array([-t[1], t[0]])


def place_people(polyline, seed, n_stand=2, n_along=1, n_cross=1, s_min=6.0, end_margin=3.0,
                 on_trail_halfwidth=0.5, speed=(0.8, 1.5), drone_speed=None, clear_fn=None, tries=60):
    """forest2: with clear_fn(x, y) -> horizontal clearance (m) from obstacles at body height, a person whose
    position or walking path comes closer than PERSON_RADIUS + 0.05 m to an obstacle is redrawn (same kind and
    arc slot, new jitter / lateral offset / crossing direction; up to `tries` times, then the closest-to-valid
    draw is kept and flagged in Person.clear)."""
    if clear_fn is None:
        return _place_people(polyline, seed, n_stand, n_along, n_cross, s_min, end_margin, on_trail_halfwidth, speed,
                             drone_speed)
    best = None
    for k in range(tries):
        ppl = _place_people(polyline, seed if k == 0 else seed * 1000 + k, n_stand, n_along, n_cross, s_min, end_margin,
                            on_trail_halfwidth, speed, drone_speed)
        for p in ppl:            # crossers start/end where the forest lets a person stand (>= 1 m off the centreline)
            if p.role == "cross":
                _trim_cross(p, clear_fn, drone_speed)
        worst = min(_min_clear(p, clear_fn) for p in ppl)
        if best is None or worst > best[0]:
            best = (worst, ppl)
        if worst >= PERSON_RADIUS + 0.05:
            break
    for p in best[1]:
        p.clear = _min_clear(p, clear_fn)
    return best[1]


def _trim_cross(p, clear_fn, drone_speed, need=PERSON_RADIUS + 0.05, step=0.25, min_off=1.0):
    a, b = np.asarray(p.path[0], float), np.asarray(p.path[-1], float)
    c = (a + b) / 2; half = np.linalg.norm(b - a) / 2; u = (b - a) / (2 * half)
    ends = []
    for sgn in (-1, 1):
        r = 0.0
        while r + step <= half and clear_fn(*(c + sgn * (r + step) * u)) >= need:
            r += step
        ends.append(c + sgn * max(r, min_off) * u)
    old_len = 2 * half; new_len = float(np.linalg.norm(ends[1] - ends[0]))
    p.path = [tuple(ends[0]), tuple(ends[1])]
    if p.t_go is not None:      # keep the time the crosser reaches the centreline
        p.t_go += (old_len / 2 - float(np.linalg.norm(c - ends[0]))) / max(p.speed, 1e-6)


def _min_clear(p, clear_fn):
    if p.kind == "stand":
        return float(clear_fn(*p.xy))
    P = np.asarray(p.path, float); out = 1e9
    for a, b in zip(P[:-1], P[1:]):
        n = max(2, int(np.linalg.norm(b - a) / 0.25) + 1)
        for f in np.linspace(0, 1, n):
            q = a + f * (b - a); out = min(out, float(clear_fn(q[0], q[1])))
    return out


def _place_people(polyline, seed, n_stand=2, n_along=1, n_cross=1, s_min=6.0, end_margin=3.0,
                  on_trail_halfwidth=0.5, speed=(0.8, 1.5), drone_speed=None):
    """People for one trail. polyline: [(x, y)] env-local trail centreline starting at the spawn.
    Standing people stand on the trail (|lateral| <= on_trail_halfwidth) in idle poses; `along` walkers
    walk 6 m back and forth along the trail (lateral within the half-width); `cross` walkers cross
    the trail on a 6 m line perpendicular to it. Arc positions are spread over [s_min, L - end_margin]."""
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
        c, t, nrm = _point_at(p, s)
        usd = rng.choice(ISAAC_CHARACTERS)
        if k == "stand":
            lat = rng.uniform(-on_trail_halfwidth, on_trail_halfwidth)
            xy = c + lat * nrm
            out.append(Person("stand", usd, rng.choice(IDLE_ANIMS), role="stand", xy=(float(xy[0]), float(xy[1])),
                              yaw=rng.uniform(-math.pi, math.pi)))
        elif k == "along":
            lat = rng.uniform(-0.4, 0.4)
            a = c + lat * nrm; b = a + 6.0 * t      # walks between s and s+6 (towards and away from the drone)
            ps = Person("walk", usd, WALK_ANIM, role="along", path=[tuple(b), tuple(a)], speed=rng.uniform(*speed),
                        t0=rng.uniform(0, 10))
            if drone_speed:   # steps onto the trail and walks towards the drone, once, 3-5 s before it arrives
                ps.t_go = (s + 6.0) / drone_speed - rng.uniform(3.0, 5.0)
            out.append(ps)
        else:
            a = c - 3.0 * nrm; b = c + 3.0 * nrm
            if rng.random() < 0.5:
                a, b = b, a
            ps = Person("walk", usd, WALK_ANIM, role="cross", path=[tuple(a), tuple(b)], speed=rng.uniform(*speed),
                        t0=rng.uniform(0, 10))
            if drone_speed:   # starts crossing 1-3 s before the drone would reach the crossing line, once
                ps.t_go = s / drone_speed - rng.uniform(1.0, 3.0)
            out.append(ps)
    return out


class PeopleTorch:
    """Analytic positions of the same people in every env (env-local), as torch tensors."""

    def __init__(self, people, device):
        self.people = people; self.device = device

    def xy(self, t):
        import torch
        return torch.tensor([p.pose(t)[:2] for p in self.people], device=self.device, dtype=torch.float32)


# ---------------------------------------------------------------------- rendering (Isaac only)
def _resolve(rel):
    from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR
    return rel if rel.startswith(("/", "http", "omniverse:")) else f"{ISAAC_NUCLEUS_DIR}/{rel}"


def _rig(skel_prim):
    from pxr import UsdSkel
    sk = UsdSkel.Skeleton(skel_prim)
    bind = np.array([[[m[i][j] for j in range(4)] for i in range(4)] for m in sk.GetBindTransformsAttr().Get()])
    return {"joints": list(sk.GetJointsAttr().Get()), "bind": bind,
            "tags": list(skel_prim.GetAttribute("controlRig:retargetTags").Get())}


def _period(y):
    y = np.asarray(y, np.float64) - np.mean(y)
    k = int(np.argmax(np.abs(np.fft.rfft(y))[1:])) + 1
    return len(y) / k


def _yaw_q(a):
    return (math.cos(a / 2), 0.0, 0.0, math.sin(a / 2))


class PeopleRenderer:
    """Spawns each person under every env prim and animates them. update(t) is cheap enough to call
    at the camera rate for tens of envs."""

    def __init__(self, people, env_paths, ground_z=0.0, ground_fn=None):
        import omni.usd
        import isaaclab.sim as sim_utils
        from pxr import Usd, UsdSkel, Vt
        self.people = people; self.env_paths = env_paths; self.ground_z = ground_z
        # forest2 fix: per-person terrain height (photoreal terrain is not flat; the hybrid version used one
        # ground height at the trail midpoint for every person)
        self.ground_fn = ground_fn
        stage = omni.usd.get_context().get_stage()
        self.stage = stage
        self.prims = []        # [person][env] prim
        self.poses = []        # per person: SkelAnimation prim shared by its copies
        self.clips = []
        self._clip_cache = {}
        biped_stage = Usd.Stage.Open(_resolve(BIPED_RIG))
        src = _rig(next(p for p in biped_stage.Traverse() if p.IsA(UsdSkel.Skeleton)))
        for i, person in enumerate(people):
            x, y, h = person.pose(0.0)
            cfg = sim_utils.UsdFileCfg(usd_path=_resolve(person.usd))
            row = []
            for e in env_paths:
                path = f"{e}/person_{i:02d}"
                cfg.func(path, cfg, translation=(x, y, self._gz(x, y)), orientation=_yaw_q(h + CHARACTER_YAW))
                row.append(stage.GetPrimAtPath(path))
            self.prims.append(row)
            clip = None
            try:
                clip = self._clip(person.anim, src, row[0])
                pose = UsdSkel.Animation.Define(stage, f"/World/people_pose_{i:02d}")
                pose.CreateJointsAttr(Vt.TokenArray(clip["joints"]))
                pose.CreateScalesAttr(Vt.Vec3hArray([(1, 1, 1)] * len(clip["joints"])))
                for prim in row:
                    skel = next(p for p in Usd.PrimRange(prim) if p.IsA(UsdSkel.Skeleton))
                    UsdSkel.BindingAPI.Apply(skel).CreateAnimationSourceRel().SetTargets([pose.GetPath()])
                self.poses.append(pose)
            except Exception as ex:  # noqa: BLE001
                print(f"[people] animation for person {i} failed ({ex!r}); bind pose kept", flush=True)
                self.poses.append(None)
            self.clips.append(clip)
            print(f"[people] {i} {person.role} {person.usd.split('/')[-1]} anim={'ok' if self.poses[-1] is not None else 'none'} "
                  f"frames={clip['n'] if clip else 0} copies={len(row)}", flush=True)
        self.update(0.0)

    def _clip(self, anim, src, prim):
        from pxr import Usd, UsdSkel, Vt, Gf
        from retarget import fk, quat_to_mat, retarget, _parents
        skel = next(p for p in Usd.PrimRange(prim) if p.IsA(UsdSkel.Skeleton))
        tgt = _rig(skel)
        key = (anim, tuple(tgt["joints"]))
        if key in self._clip_cache:
            return self._clip_cache[key]
        cs = Usd.Stage.Open(_resolve(anim))
        a = next(UsdSkel.Animation(p) for p in cs.Traverse() if p.IsA(UsdSkel.Animation))
        times = a.GetRotationsAttr().GetTimeSamples()
        rot = np.array([[[q.GetReal(), *q.GetImaginary()] for q in a.GetRotationsAttr().Get(t)] for t in times])
        trn = np.array([[list(v) for v in a.GetTranslationsAttr().Get(t)] for t in times])
        r, tr, _ = retarget(src["joints"], src["bind"], src["tags"], tgt["joints"], tgt["bind"], tgt["tags"], rot, trn)
        tp, lf = _parents(tgt["joints"]), list(tgt["tags"]).index("LeftFoot")
        fy = np.array([fk(tp, quat_to_mat(r[f]), tr[f])[1][lf, 1] for f in range(len(r))])
        stride = max(np.ptp(fy) / STANCE_FRACTION, 1e-3)
        clip = dict(joints=list(tgt["joints"]), J=len(tgt["joints"]), n=len(r),
                    rot=Vt.QuatfArray([Gf.Quatf(*map(float, q)) for q in r.reshape(-1, 4)]),
                    trans=tr.astype(np.float32), frames_per_m=_period(fy) / stride, fps=30.0)
        self._clip_cache[key] = clip
        return clip

    def _gz(self, x, y):
        if self.ground_fn is None:
            return self.ground_z
        return float(np.asarray(self.ground_fn(np.array([x]), np.array([y]))).ravel()[0])

    def update(self, t):
        from pxr import Gf, UsdGeom, Vt
        for i, person in enumerate(self.people):
            x, y, h = person.pose(t)
            w, _, _, z = _yaw_q(h + CHARACTER_YAW)
            for prim in self.prims[i]:
                xf = UsdGeom.Xformable(prim)
                ops = {op.GetOpName(): op for op in xf.GetOrderedXformOps()}
                if "xformOp:translate" in ops:
                    ops["xformOp:translate"].Set(Gf.Vec3d(x, y, self._gz(x, y)))
                if "xformOp:orient" in ops:
                    val = ops["xformOp:orient"].Get()
                    ops["xformOp:orient"].Set(Gf.Quatd(w, 0, 0, z) if isinstance(val, Gf.Quatd) else Gf.Quatf(w, 0, 0, z))
            clip, pose = self.clips[i], self.poses[i]
            if clip is None or pose is None:
                continue
            if person.kind == "walk":
                f = int(person.distance_walked(t) * clip["frames_per_m"]) % clip["n"]
            else:
                f = int((t + 3.0 * i) * clip["fps"]) % clip["n"]
            pose.GetRotationsAttr().Set(clip["rot"][f * clip["J"]:(f + 1) * clip["J"]])
            pose.GetTranslationsAttr().Set(Vt.Vec3fArray.FromNumpy(clip["trans"][f]))
