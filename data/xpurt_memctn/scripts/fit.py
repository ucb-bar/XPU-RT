#!/usr/bin/env python3
"""Fit and evaluate the memory-contention model (MCM, XPU-RT xpu-rt/memctn.py) against the current model
(k3_mmkopt rank-1 sigma x pi + direct pairs, scripts/interf.py).

  fit.py fit   [--sets co[,mc]] --out work/mcm_params.json      fit on the co-run sets (all)
  fit.py loo   [--sets co[,mc]]                                  leave-one-trace-out, job level, both models
  fit.py board --params P                                        board walker traces: entry level, both models
"""
import argparse
import collections
import json
import pickle
import statistics
import sys

import numpy as np
from scipy.optimize import least_squares

sys.path.insert(0, "/scratch2/dima/xpurt_memctn/XPU-RT/xpu-rt")
sys.path.insert(0, "/scratch2/dima/k3_mmkopt/scripts")
import memctn  # noqa: E402

BULK = "/scratch/dima/xpurt_memctn_bulk"
W = "/scratch2/dima/xpurt_memctn/work"
PROF = json.load(open("/scratch2/dima/k3_mmkopt/work/profile_iso.json"))["profile"]
BYTES = {m: v["X"] for m, v in json.load(open(f"{W}/group_bytes.json")).items()}
MODELS = ["loco", "vipl", "clip", "da2", "svla"]
REL = ["cross", "kind", "l2", "l2q", "cross_w", "kind_w", "l2_w"]
WBYTES = json.load(open(f"{W}/group_wbytes.json"))
FREE_XC = False      # fit the A-victim <- X-aggressor coupling (default fixed at 1)
PIW0 = False         # k3_hwchar prior: write streams cost the victims nothing (pi_w = 0)
USE_RW = False       # split DRAM reads / writes: pressure = pi x read MB / T + pi_w[kind] x write MB / T
GMACS = json.load(open(f"{W}/group_gmacs.json"))
USE_L2Q = True       # per-cluster L2 bandwidth term (lam_l2 x GMAC/s of same-L2 co-runners)


def t_iso(m, k, w, g):
    return PROF[m][k][str(w)][g]


def cl(cpus):
    return frozenset(c // 4 for c in cpus)


def rel_of(v, a):
    if v[2] != a[2]:
        return "cross"
    return "l2" if cl(v[4]) & cl(a[4]) else "kind"


# ------------------------------------------------------------------ observation preprocessing
def segments(inst, ov, i):
    """piecewise-constant co-runner sets over instance i: [(dt, [j...])]"""
    s, e = inst[i][5], inst[i][6]
    pts = {s, e}
    iv = []
    for j, _o in ov[i]:
        a, b = max(s, inst[j][5]), min(e, inst[j][6])
        if b > a:
            iv.append((j, a, b))
            pts.add(a); pts.add(b)
    pts = sorted(pts)
    out = []
    for a, b in zip(pts[:-1], pts[1:]):
        if b - a <= 1e-9:
            continue
        mid = 0.5 * (a + b)
        out.append((b - a, [j for j, x, y in iv if x <= mid < y]))
    return out


def prep(sets, min_dur=0.5, per_cell=None, seed=0):
    """rows: victim key, measured ratio, segments as [(dt, {(m_a, k_a, rel): sum_bytes_per_ms})], meta"""
    rows = []
    rng = np.random.default_rng(seed)
    for si, S in enumerate(sets):
        inst, ov = S["inst"], S["ov"]
        idx = range(len(inst))
        if per_cell:
            cells = collections.defaultdict(list)
            for i, x in enumerate(inst):
                cells[(x[7], x[1], x[4])].append(i)
            idx = sorted(j for c in cells.values() for j in (rng.choice(c, per_cell, replace=False)
                                                               if len(c) > per_cell else c))
        for i in idx:
            x = inst[i]
            m, g, k, w, cpus, s, e = x[:7]
            d = e - s
            if d < min_dur:
                continue
            T = t_iso(m, k, w, g)
            segs = []
            for dt, js in segments(inst, ov, i):
                q = collections.Counter()
                for j in js:
                    a = inst[j]
                    ta = t_iso(a[0], a[2], a[3], a[1])
                    rl = rel_of(x, a)
                    if USE_RW:
                        wb = WBYTES[a[0]][a[1]]
                        q[(a[0], a[2], rl)] += (BYTES[a[0]][a[1]] - wb) / ta
                        q[(a[0], a[2], rl + "_w")] += wb / ta
                    else:
                        q[(a[0], a[2], rl)] += BYTES[a[0]][a[1]] / ta
                    if rl == "l2":
                        q[(a[0], a[2], "l2q")] += 1000.0 * GMACS[a[0]][a[1]] / ta
                segs.append((dt, dict(q), [(inst[j][0], inst[j][2], inst[j][3], inst[j][1], inst[j][4]) for j in js]))
            rows.append(dict(set=si, name=S["name"], m=m, g=g, k=k, w=w, cpus=cpus, d=d, T=T, r=d / T, segs=segs,
                             node=x[7], ep=x[8], job=x[9]))
    return rows


# ------------------------------------------------------------------ MCM parameter vector
def pnames():
    n = ["log_kappa", "rho_X", "rho_A", "rhol2_X", "rhol2_A"]
    n += [f"pi_{m}_{k}" for m in MODELS for k in "XA"]
    n += [f"mu_{m}_{k}{b}" for m in MODELS for k in "XA" for b in "48"]
    n += ["lamq_X", "lamq_A", "piw_X", "piw_A", "xc_A"]
    return n


def to_params(v):
    n = pnames()
    d = dict(zip(n, v))
    return {"kappa": float(np.exp(d["log_kappa"])),
            "rho": {"X": d["rho_X"], "A": d["rho_A"]}, "rho_l2": {"X": d["rhol2_X"], "A": d["rhol2_A"]},
            "pi": {m: {k: d[f"pi_{m}_{k}"] for k in "XA"} for m in MODELS},
            "mu": {m: {f"{k}{b}": d[f"mu_{m}_{k}{b}"] for k in "XA" for b in "48"} for m in MODELS},
            "bytes": BYTES, "smax": SMAX, "gmacs": GMACS, "lam_l2": {"X": d["lamq_X"], "A": d["lamq_A"]}, "cross": {"X": 1.0, "A": d["xc_A"]},
            **({"bytes": {m: [round(b - w, 3) for b, w in zip(BYTES[m], WBYTES[m])] for m in BYTES},
                "bytes_w": WBYTES, "pi_w": {"X": d["piw_X"], "A": d["piw_A"]}} if USE_RW else {})}


FIX_KAPPA = None


def x0():
    v = [np.log(FIX_KAPPA or 30.0), 0.3, 0.3, 0.6, 0.6] + [1.0] * 10 + [0.05] * 20 + [0.0, 0.0] + ([0.0, 0.0] if PIW0 else [0.5, 0.5]) + [1.0]
    return np.array(v)


def bounds():
    lo = [np.log(FIX_KAPPA * 0.999 if FIX_KAPPA else 8.0), 0, 0, 0, 0] + [0.0] * 10 + [0.0] * 20 + [0.0, 0.0, 0.0, 0.0] + [0.0 if FREE_XC else 0.999999]
    hi = [np.log(FIX_KAPPA * 1.001 if FIX_KAPPA else 200.0), 8, 8, 8, 8] + [5.0] * 10 + [2.0] * 20 + ([0.2, 0.2] if USE_L2Q else [1e-12, 1e-12]) + ([1e-12, 1e-12] if PIW0 else [5.0, 5.0]) + [8.0 if FREE_XC else 1.000001]
    return np.array(lo), np.array(hi)


def pred_ratio(M, row):
    """harmonic time-average: d / sum(dt / s)"""
    v = memctn.Demand(p=0.0, mu=float(M.mu[row["m"]][f"{row['k']}{memctn.width_bucket(row['w'])}"]), kind=row["k"],
                      clusters=cl(row["cpus"]))
    acc = 0.0
    for dt, q, _js in row["segs"]:
        L = 0.0
        for (ma, ka, rel), b in q.items():
            if rel == "l2q":
                L += M.lam_l2[row["k"]] * b
                continue
            r0 = rel[:-2] if rel.endswith("_w") else rel
            c = M.cross[row["k"]] if r0 == "cross" else (M.rho[row["k"]] if r0 == "kind" else M.rho_l2[row["k"]])
            pi = M.pi_w[ka] if rel.endswith("_w") else float(M.pi[ma][ka])
            L += c * pi * b
        acc += dt / M.slowdown_at(v, L)
    return row["d"] / acc


FEATS = [(vk, m, k, rel) for vk in "XA" for m in MODELS for k in "XA" for rel in REL]
FIDX = {f: i for i, f in enumerate(FEATS)}
MUS = [f"mu_{m}_{k}{b}" for m in MODELS for k in "XA" for b in "48"]


class Packed:
    """rows flattened to segments for a vectorised residual"""
    def __init__(self, rows):
        import scipy.sparse as sp
        seg_row, dts, ri, ci, vals = [], [], [], [], []
        mu_idx = []
        names = pnames()
        for n, r in enumerate(rows):
            mu_idx.append(names.index(f"mu_{r['m']}_{r['k']}{memctn.width_bucket(r['w'])}"))
            for dt, q, _js in r["segs"]:
                si = len(dts)
                seg_row.append(n); dts.append(dt)
                for (ma, ka, rel), b in q.items():
                    ri.append(si); ci.append(FIDX[(r["k"], ma, ka, rel)]); vals.append(b)
        self.seg_row = np.array(seg_row); self.dt = np.array(dts)
        self.Q = sp.csr_matrix((vals, (ri, ci)), shape=(len(dts), len(FEATS)))
        self.mu_idx = np.array(mu_idx)
        self.d = np.array([r["d"] for r in rows]); self.r = np.array([r["r"] for r in rows])
        self.n = len(rows)

    def pred(self, v):
        d = dict(zip(pnames(), v))
        kap = np.exp(d["log_kappa"])
        coef = np.empty(len(FEATS))
        for i, (vk, m, k, rel) in enumerate(FEATS):
            if rel == "l2q":
                coef[i] = d[f"lamq_{vk}"]
                continue
            r0 = rel[:-2] if rel.endswith("_w") else rel
            c = (d["xc_A"] if vk == "A" else 1.0) if r0 == "cross" else (d[f"rho_{vk}"] if r0 == "kind" else d[f"rhol2_{vk}"])
            coef[i] = c * (d[f"piw_{k}"] if rel.endswith("_w") else d[f"pi_{m}_{k}"])
        L = self.Q @ coef
        knee = 0.8 * kap
        phi = np.where(L < knee, L / (1 - np.minimum(L, knee) / kap),
                       knee / 0.2 + (L - knee) / 0.04)
        mu = v[self.mu_idx][self.seg_row]
        acc = np.bincount(self.seg_row, weights=self.dt / np.minimum(1 + mu * phi, SMAX), minlength=self.n)
        return self.d / acc


SMAX = 3.0
TIE_L2 = True        # same-L2 coupling = other-cluster coupling unless the data contain same-L2 pairs


def fit(rows, prior=None, verbose=0, packed=None):
    # weight: every (trace, victim model, group, kind, width) cell counts the same
    cnt = collections.Counter((r["set"], r["m"], r["g"], r["k"], r["w"]) for r in rows)
    wts = np.array([1.0 / np.sqrt(cnt[(r["set"], r["m"], r["g"], r["k"], r["w"])]) for r in rows])
    P = packed or Packed(rows)
    lo, hi = bounds()
    names = pnames()
    used_pi = {f"pi_{m}_{k}" for r in rows for _dt, q, _ in r["segs"] for (m, k, _rel) in q}
    used_mu = {f"mu_{r['m']}_{r['k']}{memctn.width_bucket(r['w'])}" for r in rows}
    used_rho = {("rho_" if rel == "kind" else "rhol2_") + r["k"] for r in rows for _dt, q, _ in r["segs"]
                for (_m, _k, rel) in q if rel != "cross"}

    tie = TIE_L2 and not any(n.startswith("rhol2_") for n in used_rho)

    def res(v):
        if tie:
            v = v.copy(); v[3], v[4] = v[1], v[2]
        out = P.pred(v) - P.r
        reg = 0.02 * (v[5:15] - 1.0)          # weak prior: pi = 1 (compulsory bytes all reach DRAM)
        return np.concatenate([wts * out, reg])

    v0 = x0() if prior is None else prior
    sol = least_squares(res, v0, bounds=(lo, hi), loss="soft_l1", f_scale=0.05, verbose=verbose, max_nfev=400)
    xs = sol.x.copy()
    if tie:
        xs[3], xs[4] = xs[1], xs[2]
    p = to_params(xs)
    p["_tied_l2"] = tie
    p["_unidentified"] = sorted([n for n in names if (n.startswith("pi_") and n not in used_pi)
                                 or (n.startswith("mu_") and n not in used_mu)
                                 or (n[:4] == "rho_" or n[:6] == "rhol2_") and n not in used_rho])
    return p, xs


# ------------------------------------------------------------------ current model (k3_mmkopt interf.py)
def cur_predict(Mc, row):
    import interf
    f = 1.0
    for dt, _q, js in row["segs"]:
        for (ma, ka, wa, ga, cpa) in js:
            s = interf.predict(Mc, row["m"], row["k"], row["w"], ma, ka, wa)
            if s is None:
                continue
            f += dt / row["d"] * (s - 1)
    return f


def job_level(rows, predf):
    """per (set, node, ep, job): measured sum of d / sum of T vs predicted sum of T * r_hat / sum T; then median per
    (set, node)"""
    acc = collections.defaultdict(lambda: [0.0, 0.0, 0.0])
    for r in rows:
        a = acc[(r["set"], r["node"], r["ep"])]
        p = predf(r)
        a[0] += r["d"]; a[1] += r["T"]; a[2] += r["T"] * p
    per = collections.defaultdict(lambda: ([], []))
    for (s, n, _e), (d, T, P) in acc.items():
        per[(s, n)][0].append(d / T); per[(s, n)][1].append(P / T)
    return {k: (statistics.median(a), statistics.median(b)) for k, (a, b) in per.items()}


def refit_current(sets_obs, exclude):
    """the k3_mmkopt fit (interf.cmd_fit logic) on job-level observations, excluding one trace name"""
    import interf
    obs = {n: o for n, o in sets_obs.items() if n != exclude}
    sigma = collections.defaultdict(dict)
    for o in obs.values():
        if o["tag"] == "sensO":
            sigma[o["v"]][f"{o['k']}{o['w']}_other"] = round(o["s_victim"] - 1, 4)
        elif o["tag"] == "sensS":
            sigma[o["v"]][f"{o['k']}4_same"] = round(o["s_victim"] - 1, 4)
    samples = collections.defaultdict(list)
    for o in obs.values():
        for v, k, w, ag, ka, wa, meas in ((o["v"], o["k"], o["w"], o["a"], o["ka"], o["wa"], o["s_victim"]),
                                          (o["a"], o["ka"], o["wa"], o["v"], o["k"], o["w"], o["s_aggr"])):
            rel = "same" if k == ka else "other"
            if rel == "same" and w == 8:
                continue
            sg = sigma.get(v, {}).get(f"{k}{8 if w == 8 else 4}_{rel}")
            Wd = 8 - w if rel == "same" else 8
            if sg and sg > 0.02:
                samples[(ag, ka)].append((meas - 1) / (sg * min(1.0, wa / Wd)))
    pi_all = {}
    for (ag, ka), L in samples.items():
        pi_all.setdefault(ag, {})[ka] = round(statistics.median(L), 4)
    pairs = {}
    for o in obs.values():
        pairs[interf.pair_key(o["v"], o["k"], o["w"], o["a"], o["ka"], o["wa"])] = o["s_victim"]
        pairs[interf.pair_key(o["a"], o["ka"], o["wa"], o["v"], o["k"], o["w"])] = o["s_aggr"]
    return {"sigma": sigma, "pi": pi_all, "pairs": pairs}


def stats(errs):
    e = np.array(errs)
    return dict(n=len(e), mae=round(float(np.mean(np.abs(e))), 4), rmse=round(float(np.sqrt(np.mean(e ** 2))), 4),
                max=round(float(np.max(np.abs(e))), 4), bias=round(float(np.mean(e)), 4),
                under5=int(np.sum(e < -0.05)))


def load_sets(spec):
    sets = []
    for s in spec.split(","):
        sets += pickle.load(open(f"{BULK}/obs_{s}.pkl", "rb"))
    return sets


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd")
    ap.add_argument("--sets", default="co")
    ap.add_argument("--out")
    ap.add_argument("--params")
    ap.add_argument("--json")
    ap.add_argument("--fix-kappa", type=float)
    ap.add_argument("--no-l2q", action="store_true")
    ap.add_argument("--rw", action="store_true")
    ap.add_argument("--piw0", action="store_true")
    ap.add_argument("--free-xc", action="store_true")
    ap.add_argument("--per-cell", type=int, default=15)
    A = ap.parse_args()
    global FIX_KAPPA
    FIX_KAPPA = A.fix_kappa
    global USE_L2Q
    USE_L2Q = not A.no_l2q
    global USE_RW
    USE_RW = A.rw
    global PIW0
    PIW0 = A.piw0
    global FREE_XC
    FREE_XC = A.free_xc
    if A.cmd == "fit":
        rows = []
        for st in A.sets.split(","):
            rows += prep(load_sets(st), per_cell=A.per_cell if st == "walker" else None)
        p, _ = fit(rows, verbose=1)
        json.dump(p, open(A.out, "w"), indent=1)
        M = memctn.MemModel(p)
        e = [pred_ratio(M, r) - r["r"] for r in rows]
        print("in-sample instance level", stats(e))
        print(json.dumps({k: v for k, v in p.items() if k != "bytes"}, indent=0))
    elif A.cmd == "loo":
        sets = load_sets(A.sets)
        rows = prep(sets)
        cur_obs = json.load(open("/scratch2/dima/k3_mmkopt/work/interf_model.json"))["obs"]
        names = sorted({r["name"] for r in rows})
        p_all, v_all = fit(rows)
        out = []
        for nm in names:
            tr = [r for r in rows if r["name"] != nm]
            te = [r for r in rows if r["name"] == nm]
            p, _ = fit(tr, prior=v_all)
            M = memctn.MemModel(p)
            jl = job_level(te, lambda r: pred_ratio(M, r))
            Mc = refit_current(cur_obs, nm) if nm in cur_obs else None
            jc = job_level(te, lambda r: cur_predict(Mc, r)) if Mc else {}
            jc_iso = job_level(te, lambda r: 1.0)
            for key, (meas, pr) in jl.items():
                c = jc.get(key, (None, None))[1]
                # the current model returns 1 + nothing when a factor is missing: report as uncovered
                out.append(dict(name=nm, node=key[1], meas=round(meas, 4), mcm=round(pr, 4),
                                cur=None if c is None else round(c, 4), iso=round(jc_iso[key][1], 4)))
            print(nm, [(o["node"], o["meas"], o["mcm"], o["cur"]) for o in out if o["name"] == nm], flush=True)
        summ = {"mcm": stats([o["mcm"] - o["meas"] for o in out]),
                "current_rank1_refit": stats([o["cur"] - o["meas"] for o in out if o["cur"] is not None]),
                "isolated": stats([o["iso"] - o["meas"] for o in out])}
        print(json.dumps(summ, indent=1))
        if A.json:
            json.dump({"rows": out, "summary": summ}, open(A.json, "w"), indent=1)
    elif A.cmd == "lsso":
        # leave one stack out: train on co + walker runs of the other stacks, test on the held-out stack's runs
        co = load_sets("co"); wk = load_sets("walker")
        Mc = json.load(open("/scratch2/dima/k3_mmkopt/work/interf_model.json"))["model"]
        rows_co = prep(co)
        p_co, v_co = fit(rows_co)
        Mco = memctn.MemModel(p_co)
        out = {}
        for S in ("A", "B", "C2"):
            st_of = lambda n: n.split("_")[1][:-1]
            tr = prep([x for x in wk if st_of(x["name"]) != S], per_cell=A.per_cell)
            te = prep([x for x in wk if st_of(x["name"]) == S])
            p, _v = fit(rows_co + tr, prior=v_co)
            M = memctn.MemModel(p)
            r = {}
            for lab, f in (("mcm_co_walker", lambda x: pred_ratio(M, x)), ("mcm_co_only", lambda x: pred_ratio(Mco, x)),
                           ("current", lambda x: cur_predict(Mc, x)), ("isolated", lambda x: 1.0)):
                e = [f(x) - x["r"] for x in te]
                jl = job_level(te, f)
                lo = {k: v for k, v in jl.items() if te[0] and True}
                r[lab] = {"entry": stats(e), "job_run_node": stats([b - a for a, b in jl.values()])}
            # loco jobs: per job (not median): predicted vs measured job time, p99 of measured vs predicted
            out[S] = r
            json.dump(p, open(f"{W}/mcm_params_lsso_{S}.json", "w"), indent=1)
            print(S, json.dumps(r), flush=True)
        if A.json:
            json.dump(out, open(A.json, "w"), indent=1)
    elif A.cmd == "board":
        p = json.load(open(A.params))
        M = memctn.MemModel(p)
        Mc = json.load(open("/scratch2/dima/k3_mmkopt/work/interf_model.json"))["model"]
        sets = load_sets("walker")
        rows = prep(sets)
        res = collections.defaultdict(lambda: collections.defaultdict(list))
        for r in rows:
            arm = r["name"].split("_")[1]
            pm, pc = pred_ratio(M, r), cur_predict(Mc, r)
            for key in ("all", arm, f"model:{r['m']}{r['k']}"):
                res[key]["mcm"].append(pm - r["r"]); res[key]["cur"].append(pc - r["r"])
                res[key]["iso"].append(1.0 - r["r"])
        summ = {k: {m: stats(v[m]) for m in ("mcm", "cur", "iso")} for k, v in sorted(res.items())}
        for k, v in summ.items():
            print(k, "mcm", v["mcm"], "\n   cur", v["cur"], "\n   iso", v["iso"])
        # job level (loco = the deadline-critical node): per job span ratio
        jl_m = job_level(rows, lambda r: pred_ratio(M, r))
        jl_c = job_level(rows, lambda r: cur_predict(Mc, r))
        jsum = {"mcm": stats([b - a for a, b in jl_m.values()]), "cur": stats([b - a for a, b in jl_c.values()])}
        print("job level per (run, node) median:", jsum)
        if A.json:
            json.dump({"entry": summ, "job": jsum}, open(A.json, "w"), indent=1)


if __name__ == "__main__":
    main()
