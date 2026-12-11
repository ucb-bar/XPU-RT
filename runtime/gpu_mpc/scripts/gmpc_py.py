"""Python side of runtime/gpu_mpc: parameter vector, maps, the scalar reference library (ctypes), and the Go1 planner
model in CPU MuJoCo built as the loco-hybrid controller builds it (dial_go1.Go1Dial: feet-only, pyramidal cone, condim 3,
solver iterations 4 / 6, implicitfast). Env: LOCO_STUDY (dir with plant.py), GMPC_BUILD (dir with libgmpc_ref64.so)."""
import os
STUDY_ROOT = os.environ.get("XPURT_STUDY_ROOT", os.path.expanduser("~/xpurt_studies"))  # study work folders, outside the repo
import ctypes, math, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
BUILD = os.environ.get("GMPC_BUILD", os.path.join(HERE, "..", "build"))
LOCO_STUDY = os.environ.get("LOCO_STUDY", f"{STUDY_ROOT}/loco_hybrid/ctrl/rbtrain/studies/loco_hybrid")

GP = dict(DT=0, NSUB=1, H=2, HN=3, N=4, TEMP=5, MAPN=6, MAPRES=7, CX=8, CY=9, KN=10, BN=11, MU=12, VEPS=13, MEFF=14,
          GFREQ=15, DUTY=16, AMP=17, HBODY=18, VX=19, WZ=20, HC=21, HS=22, T0=23, WGAIT=24, WUP=25, WYAW=26, WVEL=27,
          WW=28, WH=29, WFH=30, JLO0=31, JHI0=32, JLO1=33, JHI1=34, JLO2=35, JHI2=36, IMPKD=37, PH0=38, PH1=39, PH2=40,
          PH3=41, UPD=42, SEED=43, SMASS=44, SI0=45, SFZMAX=51, SQZ=52, SQV=53, SQVZ=54, SQRP=55, SQYAW=56, SQW=57,
          SQWZ=58, SRF=59, SZREF=60, SVY=61, JLIM=62, COSTV1=63, WCLR=64, PENMAX=65, SLOPEMAX=66)
NP = 72
JRANGE = np.array([[-0.5, 0.5], [0.2, 1.6], [-2.6, -1.0]])
HOME_Q = np.array([0.1, 0.9, -1.8, -0.1, 0.9, -1.8, 0.1, 0.9, -1.8, -0.1, 0.9, -1.8])


def default_params(dt=0.02, nsub=1, H=16, Hn=4, N=1024, map_n=61, map_res=0.04, contact=None):
    P = np.zeros(NP, np.float32)
    g = GP
    P[g["DT"]], P[g["NSUB"]], P[g["H"]], P[g["HN"]], P[g["N"]] = dt, nsub, H, Hn, N
    P[g["TEMP"]], P[g["MAPN"]], P[g["MAPRES"]] = 0.05, map_n, map_res
    # = gmpc_common_init's contact defaults by substeps (fitted against the tangent-plane MuJoCo model)
    c = dict(KN={1: 2000.0, 2: 8000.0, 3: 16000.0}.get(nsub, 24000.0), BN=0.0, MU=0.6, VEPS=0.3 if nsub <= 2 else 0.1, MEFF=0.0)
    c.update(contact or {})
    for k, v in c.items():
        P[g[k]] = v
    P[g["GFREQ"]], P[g["DUTY"]], P[g["AMP"]], P[g["HBODY"]] = 2.0, 0.45, 0.08, 0.28
    P[g["VX"]], P[g["WZ"]], P[g["HC"]], P[g["HS"]] = 0.5, 0.0, 1.0, 0.0
    for k, v in dict(WGAIT=0.1, WUP=0.5, WYAW=0.3, WVEL=1.0, WW=1.0, WH=25.0, WFH=0.5).items():
        P[g[k]] = v
    for j in range(3):
        P[g["JLO0"] + 2 * j], P[g["JLO0"] + 2 * j + 1] = JRANGE[j]
    P[g["IMPKD"]] = 1.0
    P[g["JLIM"]] = 1.0
    P[g["WCLR"]] = 400.0
    P[g["PH0"]:g["PH0"] + 4] = [0.0, 0.5, 0.5, 0.0]
    # SRBD defaults (Go1 mass; composite inertia set by srbd_inertia())
    P[g["SMASS"]] = 12.743448
    P[g["SI0"]:g["SI0"] + 6] = [0.12337, 0.39646, 0.41698, -0.000438, -0.015343, -0.000103]   # srbd_inertia.py
    P[g["SFZMAX"]] = 150.0
    for k, v in dict(SQZ=50.0, SQV=2.0, SQVZ=1.0, SQRP=20.0, SQYAW=2.0, SQW=0.2, SQWZ=1.0, SRF=1e-5, SZREF=0.28).items():
        P[g[k]] = v
    return P


def q2act(q):
    lo = np.tile(JRANGE[:, 0], 4); hi = np.tile(JRANGE[:, 1], 4)
    return np.clip(2 * (q - lo) / (hi - lo) - 1, -1, 1)


def act2q(a):
    lo = np.tile(JRANGE[:, 0], 4); hi = np.tile(JRANGE[:, 1], 4)
    return lo + (np.clip(a, -1, 1) + 1) / 2 * (hi - lo)


def _pool(x, k, op):
    from scipy.ndimage import maximum_filter, minimum_filter
    return (maximum_filter if op == "max" else minimum_filter)(x, size=k, mode="nearest")


def make_maps(patch, res):
    """(n, n) heights -> (n, n, 8) float32 (gmpc_model.h hmap): height, d/dx, d/dy (np.gradient), foothold cost |
    filled (max filter), 0, 0, 0 (dial_go1._maps / _plan_one). The 'nearest' window extension gives the same max / min as
    dial_go1's "SAME" reduce_window with -inf / +inf padding."""
    k_edge = max(int(round(0.06 / res)) | 1, 3); k_fill = max(int(round(0.20 / res)) | 1, 3)
    edge = (_pool(patch, k_edge, "max") - _pool(patch, k_edge, "min")) > 0.04
    filled = _pool(patch, k_fill, "max")
    hole = patch < filled - 0.15
    cost = np.maximum(edge.astype(np.float32), 2.0 * hole.astype(np.float32))
    gy, gx = np.gradient(patch.astype(np.float64), res)
    z = np.zeros_like(patch)
    return np.stack([patch, gx, gy, cost, filled, z, z, z], -1).astype(np.float32)


class Ref:
    def __init__(self, prec=64):
        self.lib = ctypes.CDLL(os.path.join(BUILD, f"libgmpc_ref{prec}.so"))
        self.dt = np.float64 if prec == 64 else np.float32
        self.lib.gm_normal_c.restype = ctypes.c_float

    def _p(self, a, dt=None):
        a = np.ascontiguousarray(a, dtype=dt or self.dt)
        return a, a.ctypes.data_as(ctypes.c_void_p)

    def fo_rollout(self, P, maps, x0, act, mode=0, want_fn=False):
        H = act.shape[0]
        P, pP = self._p(P, np.float32); maps, pm = self._p(maps, np.float32)
        x0, px = self._p(x0); act, pa = self._p(act)
        xs = np.zeros((H, 37), self.dt); rew = np.zeros(H, self.dt); fn = np.zeros((H, 4), self.dt)
        self.lib.fo_rollout(pP, pm, px, pa, ctypes.c_int(H), ctypes.c_int(mode), xs.ctypes.data_as(ctypes.c_void_p),
                            rew.ctypes.data_as(ctypes.c_void_p), fn.ctypes.data_as(ctypes.c_void_p))
        return (xs, rew, fn) if want_fn else (xs, rew)

    def srbd_rollout(self, P, x0, f, con, pf):
        H = f.shape[0]
        P, pP = self._p(P, np.float32); x0, px = self._p(x0); f, pfo = self._p(f)
        con, pc = self._p(con, np.float32); pf, pp = self._p(pf, np.float32)
        xs = np.zeros((H, 13), self.dt); rew = np.zeros(H, self.dt)
        self.lib.srbd_rollout(pP, px, pfo, pc, pp, ctypes.c_int(H), xs.ctypes.data_as(ctypes.c_void_p), rew.ctypes.data_as(ctypes.c_void_p))
        return xs, rew

    def normal(self, seed, it, n, j):
        return self.lib.gm_normal_c(ctypes.c_uint(seed), ctypes.c_uint(it), ctypes.c_uint(n), ctypes.c_uint(j))


def mj_planner_model(dt_phys, map_n=61, map_res=0.04, condim=3, pyramidal=True, iterations=10, ls_iterations=20):
    """the controller's planner world model (dial_go1.Go1Dial.__init__), CPU MuJoCo. Default solver iterations 10 / 20:
    with dial_go1's 4 / 6 CPU MuJoCo is unstable while standing (the trunk sinks through the floor within 1 s at dt 20 ms)."""
    sys.path.insert(0, LOCO_STUDY)
    import mujoco
    import plant as PL
    spec = PL.build_spec(None, cam=False, timestep=dt_phys, feet_only=True, hfield_n=(map_n, map_res))
    if pyramidal:
        spec.option.cone = mujoco.mjtCone.mjCONE_PYRAMIDAL
    spec.option.iterations = iterations; spec.option.ls_iterations = ls_iterations
    for g in spec.geoms:
        if g.name in PL.FEET: g.condim = condim
        if g.name in ("trunk_collision", "head_collision"): g.contype = 0; g.conaffinity = 0
    spec.hfields[0].size = [spec.hfields[0].size[0], spec.hfields[0].size[1], 1.2, 0.5]
    m = spec.compile()
    return m


def mj_set_patch(m, patch, c0):
    """dial_go1._plan_one: hfield data = clip((patch - zbase) / 1.2, 0, 1), terrain geom at c0 = (cx, cy, zbase)"""
    import mujoco
    n = patch.shape[0]
    hd = np.clip((patch - c0[2]) / 1.2, 0, 1).ravel()
    adr = m.hfield_adr[0]; m.hfield_data[adr:adr + n * n] = hd
    tg = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "terrain"); m.geom_pos[tg] = c0


def mj_perm(m):
    """ctrl index k drives joint perm[k] (joint order FR FL RR RL x hip thigh calf)"""
    import mujoco
    sys.path.insert(0, LOCO_STUDY)
    import plant as PL
    return np.array([PL.JOINTS.index(mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, m.actuator_trnid[k, 0])) for k in range(m.nu)])


def mj_rollout(m, x0, tgt, nsub):
    """tgt: H x 12 joint targets (joint order). Returns H x 37 states after each tick."""
    import mujoco
    d = mujoco.MjData(m); perm = mj_perm(m)
    d.qpos[:] = x0[:19]; d.qvel[:] = x0[19:]
    mujoco.mj_forward(m, d)
    out = np.zeros((len(tgt), 37))
    for k, t in enumerate(tgt):
        d.ctrl[:] = t[perm]
        for _ in range(nsub):
            mujoco.mj_step(m, d)
        out[k, :19] = d.qpos; out[k, 19:] = d.qvel
    return out


def quat_angle(q1, q2):
    d = np.abs(np.sum(q1 * q2, -1)).clip(0, 1)
    return 2 * np.arccos(d)


def spline_matrix(H, Hn, dt=0.02):
    """B (H+1, Hn+1): us = B @ nodes, jax_cosmo / scipy InterpolatedUnivariateSpline k=2 (DIAL node2u) on unit vectors.
    Uses scipy (jax_cosmo mimics it; checked against jax_cosmo in check_spline())."""
    from scipy.interpolate import InterpolatedUnivariateSpline as S
    tn = np.linspace(0, dt * H, Hn + 1); tu = np.linspace(0, dt * H, H + 1)
    B = np.zeros((H + 1, Hn + 1))
    for j in range(Hn + 1):
        e = np.zeros(Hn + 1); e[j] = 1
        B[:, j] = S(tn, e, k=2)(tu)
    return B


def u2node_matrix(H, Hn, dt=0.02):
    from scipy.interpolate import InterpolatedUnivariateSpline as S
    tn = np.linspace(0, dt * H, Hn + 1); tu = np.linspace(0, dt * H, H + 1)
    A = np.zeros((Hn + 1, H + 1))
    for j in range(H + 1):
        e = np.zeros(H + 1); e[j] = 1
        A[:, j] = S(tu, e, k=2)(tn)
    return A


# ---- the controller's current planner model (dial_go1.Go1Dial, 2026-12-01): one tangent plane per foot on a mocap body,
# placed every physics step at the heightmap point under the foot (bilinear height, normal from np.gradient); impratio 1,
# pyramidal cone, condim 3, solver iterations 4 / 6; trunk / head / hfield contacts off.
def mj_tangent_model(dt_phys, iterations=4, ls_iterations=6):
    sys.path.insert(0, LOCO_STUDY)
    import mujoco
    import plant as PL
    spec = PL.build_spec(None, cam=False, timestep=dt_phys, feet_only=True, hfield_n=(3, 0.1))
    spec.option.cone = mujoco.mjtCone.mjCONE_PYRAMIDAL
    spec.option.iterations = iterations; spec.option.ls_iterations = ls_iterations; spec.option.impratio = 1.0
    for g in spec.geoms:
        if g.name == "terrain": g.contype = 0; g.conaffinity = 0
        if g.name in ("trunk_collision", "head_collision"): g.contype = 0; g.conaffinity = 0
        if g.name in PL.FEET:
            k = PL.FEET.index(g.name); g.condim = 3; g.contype = 1 << k; g.conaffinity = 0
    for k in range(4):
        b = spec.worldbody.add_body(name=f"fp{k}", mocap=True, pos=[0, 0, -1])
        b.add_geom(name=f"fplane{k}", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[0, 0, 0.05], contype=0, conaffinity=1 << k)
    return spec.compile()


def _bil(m8, ch, x, y, n, res, cx, cy):
    f = np.array([(x - cx) / res + (n - 1) / 2, (y - cy) / res + (n - 1) / 2])
    f = np.clip(f, 0, n - 1.001); i0 = np.floor(f).astype(int); t = f - i0
    ix, iy = i0; tx, ty = t
    a = m8[iy, ix, ch]; b = m8[iy, ix + 1, ch]; c = m8[iy + 1, ix, ch]; d = m8[iy + 1, ix + 1, ch]
    return (a * (1 - tx) + b * tx) * (1 - ty) + (c * (1 - tx) + d * tx) * ty


def mj_tangent_rollout(m, x0, tgt, nsub, maps, res, cx=0.0, cy=0.0, fn_out=None):
    """dial_go1._rollout on CPU MuJoCo: per physics step, place the 4 planes at the feet (geom_xpos of the last forward),
    then mj_step. tgt: H x 12 joint targets. Returns H x 37 states after each tick."""
    import mujoco
    sys.path.insert(0, LOCO_STUDY)
    import plant as PL
    d = mujoco.MjData(m); perm = mj_perm(m); n = maps.shape[0]
    feet = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, f) for f in PL.FEET]
    d.qpos[:] = x0[:19]; d.qvel[:] = x0[19:]

    def place():
        for k, g in enumerate(feet):
            x, y = d.geom_xpos[g][:2]
            h = _bil(maps, 0, x, y, n, res, cx, cy); sx = _bil(maps, 1, x, y, n, res, cx, cy); sy = _bil(maps, 2, x, y, n, res, cx, cy)
            nr = np.array([-sx, -sy, 1.0]); nr /= np.linalg.norm(nr)
            q = np.array([1 + nr[2], -nr[1], nr[0], 0.0]); q /= np.linalg.norm(q)
            d.mocap_pos[k] = [x, y, h]; d.mocap_quat[k] = q
    mujoco.mj_kinematics(m, d); place(); mujoco.mj_forward(m, d)
    out = np.zeros((len(tgt), 37))
    for k, t in enumerate(tgt):
        d.ctrl[:] = t[perm]
        for _ in range(nsub):
            place(); mujoco.mj_step(m, d)
        out[k, :19] = d.qpos; out[k, 19:] = d.qvel
        if fn_out is not None:          # per-foot normal force of the last substep
            f6 = np.zeros(6)
            for i in range(d.ncon):
                cn = d.contact[i]
                for j, g in enumerate(feet):
                    if cn.geom1 == g or cn.geom2 == g:
                        mujoco.mj_contactForce(m, d, i, f6); fn_out[k, j] += abs(f6[0])
    return out
