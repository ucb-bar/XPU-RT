#!/usr/bin/env python3
"""Interference model of the k3_mmrt study (DESIGN.md section 4).

  interf.py tables GROUPS.json --outdir D [--dur 4] [--set 1|2]   co-run tables (victim chain + aggressor chain)
  interf.py fit GROUPS.json PROFILE.json TABLES_DIR TRACES_DIR --out MODEL.json
          sigma (victim sensitivity), pi (aggressor pressure), direct-pair validation residuals
  interf.py factors SCHED.json SPEC.json PROFILE.json MODEL.json [--prev FACTORS.json] --out FACTORS.json
          one fixed-point step: overlap-weighted factors per (node, group, kind, width) from a solved table
          --damp I (k3_mmkopt): f_I = f_(I-1) + (g_I - f_(I-1)) / I instead of the monotone max

Model: s(v,k,w | a,k_a,w_a) = 1 + sigma(v,k,w',rel) * pi(a,k_a) * (w_a / W_rel), w' = 8 if w == 8 else 4,
rel = same (same cluster, other cores; W_rel = 8 - w) or other (other cluster; W_rel = 8).
"""
import argparse
import collections
import glob
import json
import os
import re
import statistics
import sys

sys.path.insert(0, "/scratch2/dima/k3_mmkopt/scripts")
from common import NODES, UP  # noqa: E402
import mm_tools as mt  # noqa: E402

REF_A = "vipl"          # reference aggressor
REF_V = "loco"          # reference victim (at width 4)
MODELS = ["loco", "vipl", "clip", "da2", "svla"]
OTHER = {"X": "A", "A": "X"}


def configs(which):
    """(victim model, kind, width, cpu offset), (aggressor model, kind, width, cpu offset), tag"""
    C = []
    if which in (0, 1):
        for v in MODELS:
            for k in "XA":
                for w in (4, 8):
                    C.append(((v, k, w, 0), (REF_A, OTHER[k], 8, 0), "sensO"))
    if which in (0, 2):
        for v in MODELS:
            for k in "XA":
                C.append(((v, k, 4, 0), (REF_A, k, 4, 4), "sensS"))
        for a in MODELS:
            if a == REF_A:
                continue
            for ka in "XA":
                C.append(((REF_V, OTHER[ka], 4, 0), (a, ka, 8, 0), "press"))
        for k in "XA":
            C.append(((REF_V, k, 4, 0), (REF_A, OTHER[k], 4, 0), "wscale"))
        C += [(("clip", "A", 8, 0), ("da2", "X", 8, 0), "val"), (("vipl", "A", 8, 0), ("clip", "X", 8, 0), "val"),
              (("svla", "A", 8, 0), ("da2", "X", 8, 0), "val"), (("da2", "X", 4, 0), ("clip", "X", 4, 4), "val")]
    return C


def tag_of(c):
    (v, k, w, o), (a, ka, wa, oa), t = c
    return f"co_{t}_{v}{k}{w}o{o}__{a}{ka}{wa}o{oa}"


def cmd_tables(A):
    groups = json.load(open(A.groups))
    os.makedirs(A.outdir, exist_ok=True)
    names = []
    for c in configs(A.set):
        (v, k, w, o), (a, ka, wa, oa), t = c
        am = a if a != v else a + "_b"
        gv, ga = groups[v]["groups"], groups[a]["groups"]
        ev = mt.chain_entries("victim", gv, mt.cpus_of(k, w, o), job_base=0, eid_base=0, root_gate=False)
        ev[0].preds = [(len(gv) - 1, 1)]
        ea = mt.chain_entries("aggr", ga, mt.cpus_of(ka, wa, oa), job_base=1, eid_base=len(gv), root_gate=False)
        ea[0].preds = [(len(gv) + len(ga) - 1, 1)]
        name = tag_of(c)
        mt.write_table(f"{A.outdir}/{name}.txt", 0.0, 100000, 1, A.dur,
                       [("victim", v, 0.0, 0.0), ("aggr", am, 0.0, 0.0)], 2, ev + ea, comment=f"co-run {t}")
        names.append(name)
    print(",".join(names))


def alone(P, m, k, w):
    return sum(P[m][k][str(w)])


def cmd_fit(A):
    P = json.load(open(A.profile))["profile"]
    obs = {}
    for tp in sorted(glob.glob(f"{A.tables}/co_*.txt")):
        name = os.path.basename(tp)[:-4]
        tr = f"{A.traces}/{name}.csv"
        if not os.path.exists(tr):
            continue
        m = re.match(r"co_(\w+?)_(\w+?)([XA])(\d)o(\d)__(\w+?)([XA])(\d)o(\d)$", name)
        t, v, k, w, o, a, ka, wa, oa = m.groups()
        rows = mt.trace_rows(tr)
        sv = mt.job_spans(rows, 1, "victim")
        sa = mt.job_spans(rows, 1, "aggr")
        if not sv or not sa:
            continue
        rv = statistics.median(sv) / alone(P, v, k, w)
        ra = statistics.median(sa) / alone(P, a, ka, wa)
        obs[name] = {"tag": t, "v": v, "k": k, "w": int(w), "a": a, "ka": ka, "wa": int(wa), "s_victim": round(rv, 4),
                     "s_aggr": round(ra, 4), "n_victim": len(sv), "n_aggr": len(sa)}
    sigma = collections.defaultdict(dict)   # sigma[v][f"{k}{w'}_{rel}"]
    for o in obs.values():
        if o["tag"] == "sensO":
            sigma[o["v"]][f"{o['k']}{o['w']}_other"] = round(o["s_victim"] - 1, 4)
        elif o["tag"] == "sensS":
            # aggressor on 4 of the 8 - 4 = 4 free cores: w_a / W_rel = 1
            sigma[o["v"]][f"{o['k']}4_same"] = round(o["s_victim"] - 1, 4)
    pi = {REF_A: {"X": 1.0, "A": 1.0}}
    for o in obs.values():
        if o["tag"] == "press":
            ref = sigma[REF_V].get(f"{o['k']}4_other")
            if ref and ref > 0.01:
                pi.setdefault(o["a"], {})[o["ka"]] = round((o["s_victim"] - 1) / ref, 4)
    # pi refit: median over every observation (both directions) whose victim sensitivity is known
    samples = collections.defaultdict(list)
    for o in obs.values():
        for v, k, w, ag, ka, wa, meas in ((o["v"], o["k"], o["w"], o["a"], o["ka"], o["wa"], o["s_victim"]),
                                          (o["a"], o["ka"], o["wa"], o["v"], o["k"], o["w"], o["s_aggr"])):
            rel = "same" if k == ka else "other"
            if rel == "same" and w == 8:
                continue
            sg = sigma.get(v, {}).get(f"{k}{8 if w == 8 else 4}_{rel}")
            W = 8 - w if rel == "same" else 8
            if sg and sg > 0.02:
                samples[(ag, ka)].append((meas - 1) / (sg * min(1.0, wa / W)))
    pi_all = {}
    for (ag, ka), L in samples.items():
        pi_all.setdefault(ag, {})[ka] = round(statistics.median(L), 4)
    pairs = {}
    for o in obs.values():
        pairs[pair_key(o["v"], o["k"], o["w"], o["a"], o["ka"], o["wa"])] = o["s_victim"]
        pairs[pair_key(o["a"], o["ka"], o["wa"], o["v"], o["k"], o["w"])] = o["s_aggr"]
    model = {"sigma": sigma, "pi": pi_all, "pi_refvictim": pi, "pairs": pairs}
    # validation: every observation's both directions predicted by the model
    val = []
    for name, o in obs.items():
        for side in ("victim", "aggr"):
            if side == "victim":
                v, k, w, a, ka, wa, meas = o["v"], o["k"], o["w"], o["a"], o["ka"], o["wa"], o["s_victim"]
            else:
                v, k, w, a, ka, wa, meas = o["a"], o["ka"], o["wa"], o["v"], o["k"], o["w"], o["s_aggr"]
            pred = predict(model, v, k, w, a, ka, wa, use_pairs=False)
            if pred is not None:
                val.append({"name": name, "side": side, "fit_input": side == "victim" and o["tag"] != "val",
                            "meas": meas, "pred": round(pred, 4), "err": round(pred - meas, 4)})
    held = [x for x in val if not x["fit_input"]]
    summ = {"n_heldout": len(held),
            "mae_heldout": round(statistics.mean(abs(x["err"]) for x in held), 4) if held else None,
            "max_abs_err_heldout": round(max(abs(x["err"]) for x in held), 4) if held else None,
            "under_predicted_by_gt_5pct": sum(1 for x in held if x["err"] < -0.05)}
    json.dump({"model": model, "obs": obs, "validation": val, "summary": summ}, open(A.out, "w"), indent=1)
    print(json.dumps(model, indent=1))
    print(json.dumps(summ))


def pair_key(v, k, w, a, ka, wa):
    return f"{v}|{k}{8 if w == 8 else 4}|{a}|{ka}{wa}"


def predict(model, v, k, w, a, ka, wa, use_pairs=True):
    if use_pairs and model.get("pairs"):
        d = model["pairs"].get(pair_key(v, k, w, a, ka, wa))
        if d is not None:
            return max(1.0, d)
    rel = "same" if k == ka else "other"
    wk = 8 if w == 8 else 4
    if rel == "same" and w == 8:
        return None
    sg = model["sigma"].get(v, {}).get(f"{k}{wk}_{rel}")
    p = model["pi"].get(a, {}).get(ka)
    if sg is None or p is None:
        return None
    W = 8 - w if rel == "same" else 8
    return 1 + max(0.0, sg) * max(0.0, p) * min(1.0, wa / W)


def cmd_factors(A):
    S = json.load(open(A.spec))
    H = S["hyperperiod_ms"]
    M = json.load(open(A.model))["model"]
    P = json.load(open(A.profile))["profile"]
    D = json.load(open(A.sched))["dispatches"]
    known = list(S["networks"])
    inst = []
    for k, v in D.items():
        node, _ = mt.split_job(v["job_name"], known)
        g = int(k.rsplit("_dispatch_", 1)[1])
        cp = mt.hw_cpus(v["hardware_target"])
        inst.append({"node": node, "model": NODES[node], "g": g, "kind": "X" if cp[0] < 8 else "A", "w": len(cp),
                     "s": float(v["start_time"]), "d": float(v["duration"])})
    prev = json.load(open(A.prev))["factors"] if A.prev else {}
    fac = collections.defaultdict(lambda: collections.defaultdict(dict))
    for d in inst:
        for kc in "XA":
            for wc in mt.WIDTHS:
                f = 1.0
                for a in inst:
                    if a is d:
                        continue
                    ov = 0.0
                    for sh in (-H, 0.0, H):
                        lo = max(d["s"], a["s"] + sh)
                        hi = min(d["s"] + d["d"], a["s"] + sh + a["d"])
                        ov += max(0.0, hi - lo)
                    if ov <= 0:
                        continue
                    s = predict(M, d["model"], kc, wc, a["model"], a["kind"], a["w"])
                    if s is None:   # same cluster at width 8: cannot co-run; skip
                        continue
                    f += ov / d["d"] * (s - 1)
                lst = fac[d["node"]][kc].setdefault(str(wc), {})
                lst[d["g"]] = max(lst.get(d["g"], 1.0), f)
    out = {}
    delta = 0.0
    for node, byk in fac.items():
        G = len(P[NODES[node]]["X"]["8"])
        out[node] = {}
        for kc, byw in byk.items():
            out[node][kc] = {}
            for wc, byg in byw.items():
                pv = prev.get(node, {}).get(kc, {}).get(wc, [1.0] * G)
                if A.damp:   # k3_mmkopt: running mean of the measured factors, step 1/round (pre-declared)
                    lam = 1.0 / A.damp
                    nv = [round(pv[g] + lam * (byg.get(g, pv[g]) - pv[g]), 4) for g in range(G)]
                else:        # k3_mmrt: monotone max
                    nv = [round(max(pv[g], byg.get(g, 1.0)), 4) for g in range(G)]
                delta = max(delta, max(abs(nv[g] / pv[g] - 1) for g in range(G)))
                out[node][kc][wc] = nv
    json.dump({"factors": out, "max_rel_change": round(delta, 4)}, open(A.out, "w"), indent=1)
    print(f"max_rel_change={delta:.4f}")


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    a = sp.add_parser("tables"); a.add_argument("groups"); a.add_argument("--outdir", required=True)
    a.add_argument("--dur", type=float, default=4.0); a.add_argument("--set", type=int, default=0)
    a = sp.add_parser("fit"); a.add_argument("groups"); a.add_argument("profile"); a.add_argument("tables")
    a.add_argument("traces"); a.add_argument("--out", required=True)
    a = sp.add_parser("factors"); a.add_argument("sched"); a.add_argument("spec"); a.add_argument("profile")
    a.add_argument("model"); a.add_argument("--prev"); a.add_argument("--out", required=True)
    a.add_argument("--damp", type=int, default=0, help="round index i >= 1: f_i = f_(i-1) + (g_i - f_(i-1)) / i")
    A = ap.parse_args()
    {"tables": cmd_tables, "fit": cmd_fit, "factors": cmd_factors}[A.cmd](A)


if __name__ == "__main__":
    main()
