"""End-to-end check of one gmpc plan (GPU or CPU backend, via gmpc_bench --in/--out) against a Python replica of the plan:
same noise (gm_normal), DIAL node splines (scipy, = jax_cosmo), the reference rollouts (fp64 or fp32 scalar build) and
DIAL's update. Reports per-sample reward error of the last iteration, node error and trajectory error.
  check_plan.py make  --model full|srbd --N 256 --H 16 --nd 2 [--terrain flat|rough] IN.bin   (writes the input + meta)
  check_plan.py cmp   IN.bin OUT.bin [--prec 64|32]
  make --gp "idx=v,..." stores a GMPC_P parameter string in the meta; run gmpc_bench with the same GMPC_P (k3-rocky).
The meta (config) is stored next to the input as IN.bin.json."""
import argparse, json, struct, sys
import numpy as np
import gmpc_py as G


def stand_state():
    m = G.mj_planner_model(0.01)
    G.mj_set_patch(m, np.zeros((61, 61)), np.array([0, 0, -0.1]))
    x = np.zeros(37); x[2] = 0.30; x[3] = 1; x[7:19] = G.HOME_Q
    return G.mj_rollout(m, x, np.tile(G.HOME_Q, (100, 1)), 1)[-1]


def make(a):
    rng = np.random.default_rng(a.seed)
    K = a.hn + 1
    meta = dict(model=a.model, N=a.N, H=a.H, nd=a.nd, hn=a.hn, nsub=a.nsub, seed=a.seed, terrain=a.terrain, costv1=a.costv1, wclr=a.wclr,
                penmax=a.penmax, slopemax=a.slopemax, jrange=[float(x) for x in a.jrange.split(",")] if a.jrange else None,
                gp=a.gp)
    if a.model == "full":
        x = stand_state()
        x[19:22] = [0.3, 0.0, 0.0]                      # moving
        n = 61
        patch = np.zeros((n, n), np.float32)
        if a.terrain.startswith("gaps"):
            sys.path.insert(0, G.LOCO_STUDY); import terrain as T
            cc = T.course([("gaps", 0.5)], seed=1)
            patch = (T.patch(cc, 1.2, 0.0, n, 0.04) - float(T.height_at(cc, 1.2, 0.0))).astype(np.float32)
        if a.terrain == "rough":
            g = rng.uniform(0, 0.06, (n // 2 + 1, n // 2 + 1)); patch = np.kron(g, np.ones((2, 2)))[:n, :n].astype(np.float32)
            patch[25:36, 30:] += 0.08                       # a step ahead
            x[2] += float(patch[30, 30])
        nodes = np.tile(G.q2act(G.HOME_Q), (K, 1)) + rng.normal(0, 0.05, (K, 12))
        cmd = [0.0, 0.0, 0.5, 0.1, 0.05, 0.13]           # cx cy vx wz heading t0
        blob = np.concatenate([x.astype(np.float32), nodes.ravel().astype(np.float32), np.array(cmd, np.float32)])
        tail = patch.ravel()
    else:
        x = np.array([0, 0, 0.28, 1, 0, 0, 0, 0.2, 0, 0, 0, 0, 0.1])
        H = a.H
        con = np.zeros((H, 4), np.float32); feet = np.zeros((H, 12), np.float32)
        fx = [0.188, 0.188, -0.188, -0.188]; fy = [-0.13, 0.13, -0.13, 0.13]
        for k in range(H):
            for l in range(4):
                ph = ((k + 1) * 0.02 * 2.0 - (0.5 if l in (1, 2) else 0.0)) % 1.0
                con[k, l] = ph < 0.55
                feet[k, 3 * l:3 * l + 3] = [fx[l] + 0.01 * k, fy[l], 0.0]
        nodes = np.zeros((K, 12)); nodes[:, 2::3] = 12.743448 * 9.81 / 2
        nodes += rng.normal(0, 2.0, (K, 12))
        cmd = [0.5, 0.0, 0.1, 0.05, 0.28, 0.13]          # vx vy wz heading zref t0
        blob = np.concatenate([x.astype(np.float32), nodes.ravel().astype(np.float32), np.array(cmd, np.float32)])
        tail = np.concatenate([con.ravel(), feet.ravel()])
    with open(a.file, "wb") as f:
        f.write(blob.tobytes()); f.write(struct.pack("<I", a.seed)); f.write(tail.astype(np.float32).tobytes())
    json.dump(meta, open(a.file + ".json", "w"))


def replica(meta, inp, prec):
    """the plan in Python + the scalar reference build; returns (nodes, rew of the last iteration, Ys, traj)"""
    full = meta["model"] == "full"
    N, H, nd, hn = meta["N"], meta["H"], meta["nd"], meta["hn"]
    K = hn + 1
    ref = G.Ref(prec)
    P = G.default_params(dt=0.02, nsub=meta["nsub"], H=H, Hn=hn, N=N)
    P[G.GP["COSTV1"]] = meta.get("costv1", 0)
    P[G.GP["WCLR"]] = meta.get("wclr", 400.0)
    P[G.GP["PENMAX"]] = meta.get("penmax", 0.0); P[G.GP["SLOPEMAX"]] = meta.get("slopemax", 0.0)
    if meta.get("jrange"):
        P[G.GP["JLO0"]:G.GP["JLO0"] + 6] = meta["jrange"]
    for kv in (meta.get("gp") or "").split(","):        # GMPC_P="idx=v,...", applied last as gmpc_bench does (k3-rocky)
        if "=" in kv:
            P[int(kv.split("=")[0])] = np.float32(float(kv.split("=")[1]))
    ns = 37 if full else 13
    p = 0
    x0 = inp[p:p + ns].astype(np.float64); p += ns
    Yb = inp[p:p + K * 12].reshape(K, 12).astype(np.float64); p += K * 12
    cmd = inp[p:p + 6]; p += 6
    seed = int(np.frombuffer(inp[p:p + 1].tobytes(), np.uint32)[0]); p += 1
    if full:
        P[G.GP["CX"]], P[G.GP["CY"]], P[G.GP["VX"]], P[G.GP["WZ"]] = cmd[0], cmd[1], cmd[2], cmd[3]
        P[G.GP["HC"]], P[G.GP["HS"]], P[G.GP["T0"]] = np.cos(cmd[4]), np.sin(cmd[4]), cmd[5]
        patch = inp[p:p + 61 * 61].reshape(61, 61)
        maps = G.make_maps(patch, 0.04)
        sigma_scale = 1.0
    else:
        P[G.GP["VX"]], P[G.GP["SVY"]], P[G.GP["WZ"]] = cmd[0], cmd[1], cmd[2]
        P[G.GP["HC"]], P[G.GP["HS"]], P[G.GP["SZREF"]], P[G.GP["T0"]] = np.cos(cmd[3]), np.sin(cmd[3]), cmd[4], cmd[5]
        con = inp[p:p + H * 4].reshape(H, 4); p += H * 4
        feet = inp[p:p + H * 12].reshape(H, 12)
        sigma_scale = 25.0
    B = G.spline_matrix(H, hn)[:H]
    sig = sigma_scale * 0.9 ** np.arange(hn + 1)[::-1]
    for it in range(nd):
        s_it = sig * 0.5 ** it
        Ys = np.zeros((N + 1, K, 12)); rew = np.zeros(N + 1); traj = None
        for n in range(N + 1):
            Y = Yb.copy()
            if n < N:
                for j in range(1, K):
                    for i in range(12):
                        Y[j, i] += np.float32(s_it[j]) * ref.normal(seed, it, n, j * 12 + i)
            if full:
                Y = np.clip(Y, -1, 1)
            Ys[n] = Y
            u = B @ Y
            if full:
                xs, r = ref.fo_rollout(P, maps, x0, u)
            else:
                xs, r = ref.srbd_rollout(P, x0, u, con, feet)
            rew[n] = r.mean()
            if n == N:
                traj = xs
        m = rew.mean(); sd = rew.std()
        logp = (rew - rew[-1]) / (sd + 1e-6) / 0.05
        w = np.exp(logp - logp.max()); w /= w.sum()
        Yb = np.einsum("n,nij->ij", w, Ys)
    return Yb, rew, Ys, traj


def cmp(a):
    meta = json.load(open(a.inp + ".json"))
    inp = np.fromfile(a.inp, np.float32)
    out = np.fromfile(a.out, np.float32)
    N, H, K = meta["N"], meta["H"], meta["hn"] + 1
    ns = 37 if meta["model"] == "full" else 13
    p = 0
    nodes = out[p:p + K * 12].reshape(K, 12); p += K * 12
    rew = out[p:p + N + 1]; p += N + 1
    Ys = out[p:p + (N + 1) * K * 12].reshape(N + 1, K, 12); p += (N + 1) * K * 12
    traj = out[p:p + H * ns].reshape(H, ns)
    Yr, rr, Ysr, tr = replica(meta, inp, a.prec)
    scale = np.abs(rr).mean()
    er = np.abs(rew - rr)
    res = dict(meta=meta, prec=a.prec,
               Ys_maxabs=float(np.abs(Ys - Ysr).max()),
               rew_maxabs=float(er.max()), rew_med_rel=float(np.median(er / (np.abs(rr) + 1e-9))), rew_max_rel=float((er / (np.abs(rr) + 1e-9)).max()),
               rew_scale=float(scale), rank_corr=float(np.corrcoef(np.argsort(np.argsort(rew)), np.argsort(np.argsort(rr)))[0, 1]),
               nodes_maxabs=float(np.abs(nodes - Yr).max()), nodes_ref_step=float(np.abs(Yr - inp[ns:ns + K * 12].reshape(K, 12)).max()),
               traj_maxabs=float(np.abs(traj - tr).max()))
    print(json.dumps(res))
    if a.json:
        json.dump(res, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd")
    m = sp.add_parser("make")
    m.add_argument("--model", default="full"); m.add_argument("--N", type=int, default=256); m.add_argument("--H", type=int, default=16)
    m.add_argument("--nd", type=int, default=2); m.add_argument("--hn", type=int, default=4); m.add_argument("--nsub", type=int, default=2)
    m.add_argument("--seed", type=int, default=7); m.add_argument("--terrain", default="flat"); m.add_argument("--costv1", type=int, default=0)
    m.add_argument("--wclr", type=float, default=400.0)
    m.add_argument("--penmax", type=float, default=0.0); m.add_argument("--slopemax", type=float, default=0.0)
    m.add_argument("--jrange", default=None)
    m.add_argument("--gp", default=None, help='GMPC_P string "idx=v,..." the bench runs with (set it there too)')
    m.add_argument("file")
    c = sp.add_parser("cmp")
    c.add_argument("inp"); c.add_argument("out"); c.add_argument("--prec", type=int, default=64); c.add_argument("--json", default=None)
    a = ap.parse_args()
    make(a) if a.cmd == "make" else cmp(a)
