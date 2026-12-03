#!/usr/bin/env python3
"""power-pareto energy-profiling harness, analysis side (2026-12-03). One harness run (ep_tables.py family, mk_ep.sh job)
-> per node variant: energy per job and in-use static power with bootstrap CIs, per-rate block statistics, the minimum
window for a target precision, the low-duty vs back-to-back energy (wake-up / race-to-idle check) and the in-walker job
times (latency profile).

Method (robust to the bimodal 6.9 / 7.5 W idle and the INA232's ~35 ms update):
  block means: INA232 samples (psamp, 20 ms) inside each block, first TRIM_S (0.3 s) dropped (switch transient + meter
    lag), the last 20 ms dropped;
  lock-in difference: each ON block minus the OFF level interpolated (in time) between its two neighbouring OFF blocks;
  idle-jump rejection: an ON block is dropped when a neighbouring OFF block's halves differ by > JUMP_OFF_W, the two
    neighbouring OFF blocks differ by > JUMP_PAIR_W, or its own halves differ by > JUMP_ON_W (a level change inside);
  rate sweep: delta_P = S + E x r over the kept blocks (r = completed jobs / block length from the walker trace):
    E = energy per job (slope, mJ), S = static / keep-awake power of the device while the node runs (intercept, W);
  bootstrap: 2000 resamples of the kept blocks, stratified by rate level -> 95 % CIs of E, S and each level's mean;
  minimum window: blocks scale as 1 / sqrt(n), so the measurement time for a 95 % half-width of +-5 % of E or +-20 mJ is
    this run's time x (half-width / target)^2;
  short-job check: E_low = delta_P / r at the lowest rate, E_b2b = the same back to back, vs the slope E (E_low - E is
    the per-job cost the low duty adds, e.g. a device wake-up; S / r is the static power charged per job at that rate).
  ep_analyze.py TAG FAMILY -> results/ep/TAG.json (+ printed summary)"""
import csv, json, math, os, re, statistics, sys
import numpy as np
sys.path.insert(0, "/scratch2/dima/power_pareto/XPU-RT/runtime/walker/tools")
import xw_table as xt

W = "/scratch2/dima/power_pareto"
TRIM_S, JUMP_OFF_W, JUMP_PAIR_W, JUMP_ON_W, NBOOT = 0.3, 0.30, 0.30, 0.45, 2000


def load(tag, fam):
    d = f"{W}/xfer/{tag}/out/ep"
    meta = json.load(open(f"{W}/eph/{fam}/meta.json"))
    log = open(f"{d}/{tag}.log").read()
    eps = [(int(m[1]), int(m[2]), int(m[3])) for m in re.finditer(r"MODEEP (\d+) mode=(\d+) base_ns=(\d+)", log)]
    m = re.search(r"RESULT modes .* end_ns=(\d+)", log)
    end = int(m[1]) if m else None
    S = np.array([(int(r["t_ns"]), int(r["power_uW"]) / 1e6) for r in csv.DictReader(open(f"{d}/{tag}.psamp.csv"))])
    idle = re.search(r"POWER idle_W=([\d.]+)", log)
    return d, meta, log, eps, end, S, float(idle[1]) if idle else None


def blocks_of(meta, eps, end):
    """[(table index, t0_ns, t1_ns)] from the mode sequence (epoch counts) and the MODEEP epoch bases"""
    base = {g: b for g, _, b in eps}
    out, g = [], 0
    items = [tuple(map(int, x.split(":"))) for x in meta["seq"].split(",")]
    for k, (ti, n) in enumerate(items):
        g0, g1 = g, g + n
        g = g1
        if g0 not in base:
            continue
        t1 = base.get(g1, end)
        if t1 is None:
            continue
        out.append((ti, base[g0], t1))
    return out


def bstats(S, t0, t1):
    a, b = t0 + TRIM_S * 1e9, t1 - 0.02e9
    v = S[(S[:, 0] >= a) & (S[:, 0] < b)]
    if len(v) < 10:
        return None
    mid = (a + b) / 2
    h1, h2 = v[v[:, 0] < mid][:, 1], v[v[:, 0] >= mid][:, 1]
    return dict(mean=float(v[:, 1].mean()), h1=float(h1.mean()), h2=float(h2.mean()), n=len(v), tmid=(a + b) / 2)


def jobs_in(d, tag, meta, ti, variant):
    """completed instances of `variant` in table ti: [(first start ns, last end ns, service ns)], group times {key: [ms]}"""
    p = f"{d}/{tag}.{ti}.csv"
    if not os.path.exists(p):
        return [], {}
    T = xt.read_table(f"{W}/eph/{meta['family']}/{meta['tables'][ti]['name']}.table")
    st = meta["variants"][variant]["steps"]
    last_node = st[-1]["node"]
    last_u1 = st[-1]["groups"][-1][1]
    inst = {}
    grp = {}
    for r in csv.DictReader(open(p)):
        e = T["ents"][int(r["entry"])]
        node = T["nodes"][e["node"]]["name"]
        if node == "ref":
            continue
        k = (int(r["epoch"]), e["inst"])
        s, en, stt = int(r["start_ns"]), int(r["end_ns"]), int(r["status"])
        I = inst.setdefault(k, dict(s=s, e=0, svc=0, ok=False, bad=False))
        I["s"] = min(I["s"], s)
        I["svc"] += en - s
        if stt != 0:
            I["bad"] = True
        if node == last_node and e["u1"] == last_u1:
            I["e"] = en
            I["ok"] = True
        grp.setdefault(f"{node}:{e['u0']}-{e['u1']}", []).append((en - s) / 1e6)
    return [(I["s"], I["e"], I["svc"]) for I in inst.values() if I["ok"] and not I["bad"]], grp


def fit(r, y):
    A = np.vstack([np.ones_like(r), r]).T
    c, *_ = np.linalg.lstsq(A, y, rcond=None)
    return float(c[0]), float(c[1])


D0 = np.concatenate([[1e-4], np.geomspace(0.003, 0.6, 60)])


def fit_sat(r, u, y):
    """dP = E r + S min(1, u / d0): energy per job E plus an in-use static S that ramps with the device duty u and
    saturates at d0 (d0 ~ 0: a constant in-use static, the linear fit). Linear least squares in (E, S) on a d0 grid."""
    best = None
    for d0 in D0:
        A = np.vstack([r, np.minimum(1.0, u / d0)]).T
        c, *_ = np.linalg.lstsq(A, y, rcond=None)
        sse = float(((A @ c - y) ** 2).sum())
        if best is None or sse < best[0]:
            best = (sse, float(c[0]), float(c[1]), float(d0))
    return best[1], best[2], best[3], best[0]


def main(tag, fam):
    d, meta, log, eps, end, S, idle = load(tag, fam)
    B = blocks_of(meta, eps, end)
    stats = [bstats(S, t0, t1) for _, t0, t1 in B]
    jobs_cache = {}
    out = {"tag": tag, "family": fam, "idle_W": idle, "block_s": meta["block_s"], "n_blocks": len(B),
           "params": dict(trim_s=TRIM_S, jump_off_W=JUMP_OFF_W, jump_pair_W=JUMP_PAIR_W, jump_on_W=JUMP_ON_W, nboot=NBOOT),
           "off_levels_W": [round(s["mean"], 3) for (ti, _, _), s in zip(B, stats) if ti == 0 and s], "variants": {}}
    rows = []
    for k, ((ti, t0, t1), s) in enumerate(zip(B, stats)):
        if ti == 0 or s is None:
            continue
        tb = meta["tables"][ti]
        v = tb["variant"]
        prev = next((j for j in range(k - 1, -1, -1) if B[j][0] == 0 and stats[j]), None)
        nxt = next((j for j in range(k + 1, len(B)) if B[j][0] == 0 and stats[j]), None)
        if prev is None or nxt is None:
            continue
        A_, C_ = stats[prev], stats[nxt]
        off = A_["mean"] + (C_["mean"] - A_["mean"]) * (s["tmid"] - A_["tmid"]) / (C_["tmid"] - A_["tmid"])
        why = []
        if abs(A_["h1"] - A_["h2"]) > JUMP_OFF_W or abs(C_["h1"] - C_["h2"]) > JUMP_OFF_W:
            why.append("off-halves")
        if abs(A_["mean"] - C_["mean"]) > JUMP_PAIR_W:
            why.append("off-pair")
        if ti not in jobs_cache:
            jobs_cache[ti] = jobs_in(d, tag, meta, ti, v)
        J, _ = jobs_cache[ti]
        jb = [j for j in J if t0 <= j[1] < t1]
        if len(jb) >= 8 and abs(s["h1"] - s["h2"]) > JUMP_ON_W:   # few jobs per block (events): halves differ by design
            why.append("on-halves")
        dur = (t1 - t0) / 1e9
        rows.append(dict(block=k, table=tb["name"], variant=v, level=ti, chained=tb["chained"], t_s=(t0 - B[0][1]) / 1e9, dur_s=dur,
                         P_on=s["mean"], P_off=off, delta=s["mean"] - off, rate=len(jb) / dur, duty=sum(j[2] for j in jb) / 1e9 / dur,
                         keep=not why, why=why))
    out["blocks"] = [{k_: (round(v_, 4) if isinstance(v_, float) else v_) for k_, v_ in r.items()} for r in rows]
    rng = np.random.default_rng(1)
    run_s = (B[-1][2] - B[0][1]) / 1e9
    for v, vm in meta["variants"].items():
        R = [r for r in rows if r["variant"] == v and r["keep"]]
        dropped = [r for r in rows if r["variant"] == v and not r["keep"]]
        if len(R) < 3:
            out["variants"][v] = {"error": f"only {len(R)} kept blocks", "dropped": len(dropped)}
            continue
        r = np.array([x["rate"] for x in R]); y = np.array([x["delta"] for x in R]); lv = np.array([x["level"] for x in R])
        u = np.array([x["duty"] for x in R])
        S0, E = fit(r, y)
        Es, Ss, d0, sse = fit_sat(r, u, y)
        # model choice by BIC: (prop) dP = E r; (lin) + constant S; (sat) + S ramping to duty d0
        E1 = float((r @ y) / (r @ r))
        sse1, sse2 = float(((y - E1 * r) ** 2).sum()), float(((y - S0 - E * r) ** 2).sum())
        nn = len(y)
        bic = {"prop": nn * math.log(max(sse1, 1e-12) / nn) + 1 * math.log(nn),
               "lin": nn * math.log(max(sse2, 1e-12) / nn) + 2 * math.log(nn),
               "sat": nn * math.log(max(sse, 1e-12) / nn) + 3 * math.log(nn)}
        if d0 >= D0[-1] or d0 > float(u.max()) or d0 <= D0[0] or Ss < 0 or Es <= 0:
            bic["sat"] = float("inf")                         # ramp not resolved inside the measured duties / unphysical
        if S0 < 0:
            bic["lin"] = float("inf")
        form = min(bic, key=bic.get)
        chosen = {"prop": {"energy_mJ": round(1e3 * E1, 3), "static_W": 0.0, "static_duty0": 0.0},
                  "lin": {"energy_mJ": round(1e3 * E, 3), "static_W": round(S0, 4), "static_duty0": 0.0},
                  "sat": {"energy_mJ": round(1e3 * Es, 3), "static_W": round(Ss, 4), "static_duty0": round(d0, 4)}}[form]
        res = y - (S0 + E * r)
        levels = sorted(set(lv))
        idx = {L: np.where(lv == L)[0] for L in levels}
        bs, bss = [], []
        for _ in range(NBOOT):
            ii = np.concatenate([rng.choice(idx[L], len(idx[L])) for L in levels])
            if len(set(r[ii])) < 2:
                continue
            bs.append(fit(r[ii], y[ii]))
            if len(bss) < 400:
                bss.append(fit_sat(r[ii], u[ii], y[ii])[:3])
        bs, bss = np.array(bs), np.array(bss)
        if len(levels) < 2 or bs.ndim < 2 or len(bs) < 50:     # one rate level kept: energy per job from that level only
            E1 = float((r @ y) / (r @ r))
            out["variants"][v] = {"desc": vm["desc"], "kind": vm["kind"], "width": vm["width"], "energy_mJ": round(1e3 * E1, 3),
                                  "energy_ci_mJ": None, "static_W": 0.0, "static_ci_W": None, "fit_rms_W": None, "form": "prop",
                                  "chosen": {"energy_mJ": round(1e3 * E1, 3), "static_W": 0.0, "static_duty0": 0.0},
                                  "note": f"{len(levels)} rate level(s) kept: no slope / static fit", "n_blocks": len(R),
                                  "dropped_blocks": len(dropped)}
            continue
        ci = lambda a: [float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))]
        lev = []
        for L in levels:
            ii = idx[L]
            mb = [float(np.mean(y[rng.choice(ii, len(ii))])) for _ in range(NBOOT)]
            rr = float(r[ii].mean())
            lev.append(dict(table=meta["tables"][L]["name"], chained=meta["tables"][L]["chained"], n=len(ii), rate_hz=round(rr, 3),
                            duty=round(float(np.mean([R[i]["duty"] for i in ii])), 4), delta_W=round(float(y[ii].mean()), 4),
                            delta_ci_W=[round(x, 4) for x in ci(mb)], block_sd_W=round(float(np.std(y[ii], ddof=1)) if len(ii) > 1 else 0.0, 4),
                            E_per_job_mJ=round(1e3 * float(y[ii].mean()) / rr, 3) if rr > 0 else None))
        Eci = ci(bs[:, 1]); Sci = ci(bs[:, 0])
        hw = (Eci[1] - Eci[0]) / 2 * 1e3                    # mJ
        Emj = E * 1e3
        # this variant's share of the run (its ON blocks + as many OFF blocks)
        share = sum(x["dur_s"] for x in rows if x["variant"] == v) * 2
        need = lambda tgt: share * (hw / tgt) ** 2 if tgt > 0 else None
        low = min(lev, key=lambda x: x["rate_hz"]); b2b = [x for x in lev if x["chained"]]
        # latency profile from all completed jobs of this variant
        lat, grp = [], {}
        for L in levels:
            J, G = jobs_cache[L]
            lat += [(j[1] - j[0]) / 1e6 for j in J]
            for kk, vv in G.items():
                grp.setdefault(kk, []).extend(vv)
        q = lambda a, p: float(np.percentile(a, p)) if a else None
        out["variants"][v] = {
            "desc": vm["desc"], "kind": vm["kind"], "width": vm["width"],
            "energy_mJ": round(Emj, 3), "energy_ci_mJ": [round(1e3 * x, 3) for x in Eci],
            "static_W": round(S0, 4), "static_ci_W": [round(x, 4) for x in Sci],
            "fit_rms_W": round(float(np.sqrt((res ** 2).mean())), 4),
            "form": form, "bic": {k_: (round(v_, 2) if v_ != float("inf") else None) for k_, v_ in bic.items()}, "chosen": chosen,
            "prop": {"energy_mJ": round(1e3 * E1, 3), "fit_rms_W": round(math.sqrt(sse1 / nn), 4)},
            "sat": {"energy_mJ": round(1e3 * Es, 3), "energy_ci_mJ": [round(1e3 * x, 3) for x in ci(bss[:, 0])],
                    "static_W": round(Ss, 4), "static_ci_W": [round(x, 4) for x in ci(bss[:, 1])], "duty0": round(d0, 4),
                    "duty0_ci": [round(x, 4) for x in ci(bss[:, 2])], "fit_rms_W": round(math.sqrt(sse / len(y)), 4),
                    "active_W": None}, "n_blocks": len(R), "dropped_blocks": len(dropped),
            "dropped_why": [x["why"] for x in dropped], "levels": lev,
            "E_low_mJ": low["E_per_job_mJ"], "E_b2b_mJ": b2b[0]["E_per_job_mJ"] if b2b else None,
            "short_job_extra_mJ": round(low["E_per_job_mJ"] - Emj, 3) if low["E_per_job_mJ"] is not None else None,
            "window_s": round(share, 1), "min_window_s_5pct": round(need(0.05 * abs(Emj)), 1) if Emj else None,
            "min_window_s_20mJ": round(need(20.0), 1),
            "job_ms": {"p50": q(lat, 50), "p90": q(lat, 90), "p99": q(lat, 99), "max": max(lat) if lat else None, "n": len(lat)},
            "group_ms_p50": {kk: round(statistics.median(vv), 4) for kk, vv in sorted(grp.items())}}
        x = out["variants"][v]
        if "sat" in x and x["job_ms"]["p50"]:
            x["sat"]["active_W"] = round(x["sat"]["energy_mJ"] / x["job_ms"]["p50"], 3)   # mJ / ms: power while it runs
    out["run_s"] = round(run_s, 1)
    os.makedirs(f"{W}/results/ep", exist_ok=True)
    json.dump(out, open(f"{W}/results/ep/{tag}.json", "w"), indent=1)
    print(f"{tag} ({fam}): idle {idle} W, OFF levels {min(out['off_levels_W'], default=0):.2f}-{max(out['off_levels_W'], default=0):.2f} W, run {run_s:.0f} s")
    for v, x in out["variants"].items():
        if "error" in x or "note" in x:
            print(" ", v, x); continue
        print(f"  {v:10s} E {x['energy_mJ']:8.2f} mJ [{x['energy_ci_mJ'][0]:.2f}, {x['energy_ci_mJ'][1]:.2f}]  S {x['static_W']:+.3f} W "
              f"[{x['static_ci_W'][0]:+.3f}, {x['static_ci_W'][1]:+.3f}]  rms {x['fit_rms_W']:.3f}  blocks {x['n_blocks']} (-{x['dropped_blocks']})  "
              f"E_low {x['E_low_mJ']} E_b2b {x['E_b2b_mJ']}  job p50 {x['job_ms']['p50'] and round(x['job_ms']['p50'],3)} ms  "
              f"win5% {x['min_window_s_5pct']} s win20mJ {x['min_window_s_20mJ']} s")
        q = x["sat"]
        print(f"    chosen {x['form']}: {x['chosen']}  (bic {x['bic']})")
        print(f"    saturating: E {q['energy_mJ']} mJ {q['energy_ci_mJ']}  S {q['static_W']} W {q['static_ci_W']} at duty >= {q['duty0']} "
              f"{q['duty0_ci']}  rms {q['fit_rms_W']}  active {q['active_W']} W")
        for l in x["levels"]:
            print(f"      {l['table']:22s} r {l['rate_hz']:8.2f} Hz duty {l['duty']:.3f} dP {l['delta_W']:+.3f} W {l['delta_ci_W']} sd {l['block_sd_W']} E/job {l['E_per_job_mJ']} mJ")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
