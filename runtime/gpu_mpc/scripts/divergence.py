"""Where rung B diverges from the tangent-plane MuJoCo model: per tick, median trunk-position error and the fraction of
feet whose contact state (normal force > 1 N) differs between gmpc and MuJoCo, over DIAL-style action splines.
Usage: divergence.py [--nsub 2] [--terrain flat|rough] [--sigma 0.3] [--out F.json]"""
import argparse, json
import numpy as np
import gmpc_py as G
import validate_fo as VF


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nsub", type=int, default=2); ap.add_argument("--terrain", default="flat"); ap.add_argument("--sigma", type=float, default=0.3)
    ap.add_argument("--H", type=int, default=16); ap.add_argument("--out", default=None)
    a = ap.parse_args()
    rng = np.random.default_rng(0); n, res = 61, 0.04
    patch = np.zeros((n, n), np.float32)
    if a.terrain == "rough":
        g = rng.uniform(0, 0.06, (n // 2 + 1, n // 2 + 1)); patch = np.kron(g, np.ones((2, 2)))[:n, :n].astype(np.float32)
    maps = G.make_maps(patch, res)
    m = G.mj_tangent_model(0.02 / a.nsub)
    mt = ("tangent", m, maps, res)
    states = VF.start_states(mt, a.nsub, 6, rng, float(patch[n // 2, n // 2]))
    acts = VF.sample_actions(np.random.default_rng(100), 8, a.H, 4, a.sigma, G.q2act(G.HOME_Q))
    P = G.default_params(dt=0.02, nsub=a.nsub, H=a.H)
    ref = G.Ref(64)
    PE, MIS = [], []
    for x0 in states:
        for u in acts:
            fm = np.zeros((a.H, 4))
            xm = G.mj_tangent_rollout(m, x0, G.act2q(u), a.nsub, maps, res, fn_out=fm)
            xr, _, fr = ref.fo_rollout(P, maps, x0, u, want_fn=True)
            PE.append(np.linalg.norm(xm[:, :3] - xr[:, :3], axis=1))
            MIS.append(((fm > 1.0) != (fr > 1.0)).mean(1))
    PE = np.array(PE); MIS = np.array(MIS)
    first = [int(np.argmax(m_ > 0)) if (m_ > 0).any() else -1 for m_ in MIS]
    out = dict(nsub=a.nsub, terrain=a.terrain, sigma=a.sigma, n=len(PE),
               pos_err_med_mm=(np.median(PE, 0) * 1e3).round(2).tolist(), contact_mismatch_frac=MIS.mean(0).round(3).tolist(),
               first_mismatch_tick_med=float(np.median([f for f in first if f >= 0])) if any(f >= 0 for f in first) else None,
               frac_rollouts_with_mismatch=float(np.mean([f >= 0 for f in first])))
    print(json.dumps(out))
    if a.out:
        json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
