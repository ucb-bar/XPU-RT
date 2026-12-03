"""Rung B validation: gmpc full-order rollouts (fp64 reference build) vs CPU MuJoCo on the controller's Go1 planner model.
Start states: standing (settled at the home pose) and mid-trot states (MuJoCo, from noisy trot-like action splines);
action sequences: DIAL node splines (Hnode 4, quadratic) around the home action with noise sigma.
Reports per-tick error (trunk position, orientation, joints) and the reward error.
References (CPU MuJoCo, feet-only Go1 on the same patch): "planner" = dial_go1's model at timestep dt / nsub (pyramidal,
condim 3; solver iterations 10 / 20, see gmpc_py.mj_planner_model), "plant" = 5 ms, elliptic, condim 6, impratio 10
(plant.py's solver options). --mjcmp adds MuJoCo-planner-at-20-ms vs plant as the baseline discretisation error.
Usage: validate_fo.py [--dt 0.02] [--nsub 1] [--ref planner|plant] [--terrain flat|rough|stairs] [--fit] [--out F.json]"""
import argparse, itertools, json, sys
import numpy as np
import gmpc_py as G


def mjroll(m, x0, tgt, nsub):
    if isinstance(m, tuple):
        return G.mj_tangent_rollout(m[1], x0, tgt, nsub, m[2], m[3])
    return G.mj_rollout(m, x0, tgt, nsub)


def start_states(m, nsub, n, rng, patch_z0=0.0, H0=50):
    """settle at home, then run n trot-ish random rollouts of H0 ticks; return states (standing + from the rollouts)"""
    x = np.zeros(37); x[2] = 0.30 + patch_z0; x[3] = 1; x[7:19] = G.HOME_Q
    xs = mjroll(m, x, np.tile(G.HOME_Q, (50, 1)), nsub)
    stand = xs[-1].copy()
    out = [stand]
    a0 = G.q2act(G.HOME_Q)
    B = G.spline_matrix(H0, 8)
    for i in range(n - 1):
        Y = a0 + rng.normal(0, 0.25, (9, 12)); Y[0] = a0
        us = (B @ Y)[:H0]
        xr = mjroll(m, stand, G.act2q(us), nsub)
        k = rng.integers(10, H0)
        if xr[k, 2] - patch_z0 > 0.18:
            out.append(xr[k])
    return out


def sample_actions(rng, n, H, Hn, sigma, a_center):
    B = G.spline_matrix(H, Hn)
    out = []
    for _ in range(n):
        Y = a_center + rng.normal(0, sigma, (Hn + 1, 12)); Y[0] = a_center
        Y = np.clip(Y, -1, 1)
        out.append(np.clip((B @ Y)[:H], -1, 1))
    return out


def errors(xm, xr):
    pe = np.linalg.norm(xm[:, :3] - xr[:, :3], axis=1)
    oe = G.quat_angle(xm[:, 3:7], xr[:, 3:7])
    je = np.abs(xm[:, 7:19] - xr[:, 7:19]).max(1)
    return pe, oe, je


def ref_model(kind, dt, nsub, n, res, patch, c0):
    if kind == "tangent":
        return ("tangent", G.mj_tangent_model(dt / nsub), G.make_maps(patch, res), res), nsub
    if kind == "planner":
        m = G.mj_planner_model(dt / nsub, n, res); ns = nsub
    else:
        import mujoco
        m = G.mj_planner_model(0.005, n, res, condim=6, pyramidal=False); m.opt.impratio = 10.0; ns = int(round(dt / 0.005))
    G.mj_set_patch(m, patch, c0)
    return m, ns


MJ_CACHE = {}


def run(args, contact, states, acts, m, P0, maps, ref, quiet=False, other=None):
    """other: (model, nsub) of a second MuJoCo model compared instead of gmpc"""
    P = P0.copy()
    for k, v in contact.items():
        P[G.GP[k]] = v
    PE, OE, JE, RE, LIM = [], [], [], [], 0
    run.hits = []
    for i, x0 in enumerate(states):
        for j, a in enumerate(acts):
            key = (id(m), i, j, id(acts))
            if key not in MJ_CACHE:
                MJ_CACHE[key] = mjroll(m, x0, G.act2q(a), args.mj_nsub)
            xm = MJ_CACHE[key]
            if other is not None:
                xr = mjroll(other[0], x0, G.act2q(a), other[1])
            else:
                xr, rr = ref.fo_rollout(P, maps, x0, a)
            pe, oe, je = errors(xm, xr)
            PE.append(pe); OE.append(oe); JE.append(je)
            mm = m[1] if isinstance(m, tuple) else m
            h = int(np.any(xm[:, 7:19] < mm.jnt_range[1:, 0] + 1e-3) or np.any(xm[:, 7:19] > mm.jnt_range[1:, 1] - 1e-3))
            LIM += h; run.hits.append(h)
    return np.array(PE), np.array(OE), np.array(JE), LIM


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dt", type=float, default=0.02); ap.add_argument("--nsub", type=int, default=1)
    ap.add_argument("--H", type=int, default=16); ap.add_argument("--terrain", default="flat")
    ap.add_argument("--nstates", type=int, default=6); ap.add_argument("--nact", type=int, default=8)
    ap.add_argument("--sigma", type=float, nargs="+", default=[0.1, 0.3, 1.0])
    ap.add_argument("--fit", action="store_true"); ap.add_argument("--contact", default="{}")
    ap.add_argument("--out", default=None); ap.add_argument("--ref", default="planner")
    ap.add_argument("--mjcmp", action="store_true"); ap.add_argument("--grid", default=None)
    ap.add_argument("--mjcmp_ref", default="tangent"); ap.add_argument("--mjcmp_nsub", type=int, default=2)
    a = ap.parse_args()
    rng = np.random.default_rng(0)
    n, res = 61, 0.04
    if a.terrain == "flat":
        patch = np.zeros((n, n), np.float32)
    elif a.terrain == "rough":
        g = rng.uniform(0, 0.06, (n // 2 + 1, n // 2 + 1)); patch = np.kron(g, np.ones((2, 2)))[:n, :n].astype(np.float32)
    elif a.terrain == "stairs":
        x = (np.arange(n) - (n - 1) / 2) * res; z = np.clip(np.floor((x + 0.10) / 0.30) + 1, 0, 3) * 0.08
        patch = np.tile(z, (n, 1)).astype(np.float32)
    c0 = np.array([0.0, 0.0, float(patch.min()) - 0.1])
    m, a.mj_nsub = ref_model(a.ref, a.dt, a.nsub, n, res, patch, c0)
    other = None
    if a.mjcmp:
        other = ref_model(a.mjcmp_ref, a.dt, a.mjcmp_nsub, n, res, patch, c0)
    maps = G.make_maps(patch, res)
    P0 = G.default_params(dt=a.dt, nsub=a.nsub, H=a.H)
    ref = G.Ref(64)
    z0 = float(patch[n // 2, n // 2])
    states = start_states(m, a.mj_nsub, a.nstates, rng, z0)
    a_c = G.q2act(G.HOME_Q)
    contact = json.loads(a.contact)
    if a.fit:
        acts = sample_actions(rng, 4, a.H, 4, 0.3, a_c)
        best = None
        grid = json.loads(a.grid) if a.grid else dict(KN=[1500, 3000, 6000, 12000], BN=[50, 150, 400], VEPS=[0.02, 0.1], MEFF=[0.0, 1.0, 3.0])
        for vals in itertools.product(*grid.values()):
            c = dict(zip(grid.keys(), vals))
            pe, oe, je, _ = run(a, c, states[:4], acts, m, P0, maps, ref)
            score = np.mean(pe[:, -1]) / 0.05 + np.mean(oe[:, -1]) / 0.1 + np.mean(je[:, -1]) / 0.1
            if np.isfinite(score) and (best is None or score < best[0]):
                best = (score, c)
        print("fit:", best)
        contact = best[1]
    res_all = dict(dt=a.dt, nsub=a.nsub, H=a.H, terrain=a.terrain, ref=a.ref, mjcmp=(a.mjcmp_ref, a.mjcmp_nsub) if a.mjcmp else None,
                   contact=contact, nstates=len(states), rows=[])
    for s in a.sigma:
        acts = sample_actions(np.random.default_rng(100), a.nact, a.H, 4, s, a_c)
        pe, oe, je, lim = run(a, contact, states, acts, m, P0, maps, ref, other=other)
        ticks = [0, 3, 7, a.H - 1]
        hits = np.array(run.hits, bool)
        sub = {}
        for nm_, msk in (("limit_hit", hits), ("no_limit", ~hits)):
            if msk.any():
                sub[nm_] = dict(n=int(msk.sum()), pos_med16=float(np.median(pe[msk, -1])), pos_p90_16=float(np.percentile(pe[msk, -1], 90)),
                                ori_med16=float(np.median(oe[msk, -1])), jnt_med16=float(np.median(je[msk, -1])), jnt_p90_16=float(np.percentile(je[msk, -1], 90)))
        row = dict(sigma=s, n=len(pe), limit_hits=lim, split=sub,
                   pos_med=[float(np.median(pe[:, t])) for t in ticks], pos_p90=[float(np.percentile(pe[:, t], 90)) for t in ticks],
                   ori_med=[float(np.median(oe[:, t])) for t in ticks], ori_p90=[float(np.percentile(oe[:, t], 90)) for t in ticks],
                   jnt_med=[float(np.median(je[:, t])) for t in ticks], jnt_p90=[float(np.percentile(je[:, t], 90)) for t in ticks],
                   ticks=[t + 1 for t in ticks])
        res_all["rows"].append(row)
        print(f"sigma {s}: n {len(pe)} limit-hit rollouts {lim}; ticks {row['ticks']}")
        print("   trunk pos med/p90 (mm):", np.round(np.array(row['pos_med']) * 1e3, 1), np.round(np.array(row['pos_p90']) * 1e3, 1))
        print("   orient med/p90 (deg): ", np.round(np.degrees(row['ori_med']), 2), np.round(np.degrees(row['ori_p90']), 2))
        print("   joints max med/p90 (rad):", np.round(row['jnt_med'], 3), np.round(row['jnt_p90'], 3))
    if a.out:
        json.dump(res_all, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
