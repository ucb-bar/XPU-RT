"""Pairwise measured co-run factors for a solved K1 schedule (k1-gran, Q623; opt-in: XPURT_PAIR_FACTORS=<json>).

The table (k1-gran code/pair_table.py, from canonical-walker board traces) gives, per victim network, the slowdown of
its board-safe planned execution when a given network runs on the other harts of the SAME cluster, or on the OTHER
cluster, for >= 30 % of the victim job's execution (p95 of measured / planned when measured >= 20 times, which
replaces the blanket board-safe margin and can be < 1; else floored at 1.0; unmeasured pairs keep the board-safe cost). A factor applies to a job only when that pairing overlaps it in the schedule.

retime(): replays the schedule as the walker runs a time-triggered table (an entry starts at its planned start, or
later when its harts, its previous op group or its frame-edge producer are not done), with every job's duration
scaled by the largest factor of the co-runners that overlap it; overlaps move when durations grow, so this iterates
(factors only grow) until the set of factors is stable. check(): late jobs after the retime (the student needs
`stu_margin_ms` before its window end) and per-hart busy against the cap.
"""
import collections
import re
import json
import os

STANDIN = {"map": "map", "vad": "vad"}
ALIAS = {"stu_dg5": "stu", "stu": "stu", "da2": "da2s", "da2s": "da2s", "clips": "clips", "vipl": "vipl", "sup": "sup"}
OVL = 0.3


def canon(net):
    net = re.sub(r"__[cs]\d+$", "", net)          # k1-optab t9: nav-chain copies <net>__c<k> and support copies <net>__s<k> share their network's factors
    if net.startswith("mpc_"):
        return "mpc"
    return ALIAS.get(net, STANDIN.get(net, net))


def load(path=None):
    path = path or os.environ.get("XPURT_PAIR_FACTORS")
    if not path:
        return None
    with open(path) as f:
        return json.load(f)["factors"]


def _hart(m):
    """K1 hart number: CPU_P#0-3 -> 0-3 (cluster 0), CPU_E#0-3 -> 4-7 (cluster 1); the table and replay are K1-only"""
    k, i = m.split("#")
    if k not in ("CPU_P", "CPU_E") or not 0 <= int(i) < 4:
        raise ValueError(f"pair factors: {m} is not a K1 hart (CPU_P#0-3, CPU_E#0-3); the co-run table is K1-only")
    return int(i) + (0 if k == "CPU_P" else 4)


def _net_of(job, names):
    # k1-optab t9: a one-shot (aperiodic) network's job name is the network name itself (no instance number)
    return next((n for n in names if job == n or (job.startswith(n) and job[len(n):].isdigit())), None)


def factor(table, victim, same, other, key="factor"):
    """the victim's factor: per side the largest measured factor over the overlapping co-runners, or the side's
    no-co-runner ('-') factor when nothing overlaps there; the larger side wins; unmeasured pairs count 1.0 (board-safe)"""
    t = table.get(canon(victim)) or {}
    f = None
    for side, cos in (("same", same), ("other", other)):
        T = t.get(side) or {}
        if cos:
            v = max(float((T.get(canon(c)) or {}).get(key, 1.0)) for c in cos)
        else:
            v = float((T.get("-") or {}).get(key, 1.0))
        f = v if f is None else max(f, v)
    return 1.0 if f is None else f


def retime(dispatches, spec, table, iters=8, key="factor"):
    nets = spec["networks"]
    names = sorted(nets, key=len, reverse=True)
    rows = []
    for k, d in (dispatches.items() if isinstance(dispatches, dict) else enumerate(dispatches)):
        job = str(d["job_name"])
        n = _net_of(job, names)
        g = int(str(k).rsplit("_dispatch_", 1)[1]) if "_dispatch_" in str(k) else int(d.get("id", 0))
        rows.append({"key": k, "job": job, "net": n, "inst": int(job[len(n):]) if (n and job[len(n):]) else 0, "g": g,
                     "harts": [_hart(m) for m in str(d["hardware_target"]).split("+")],
                     "s0": float(d["start_time"]), "d0": float(d["duration"]),
                     "rel_us": d.get("release_us")})
    rows.sort(key=lambda r: (r["s0"], r["g"]))
    jrel = {}
    for r in rows:
        if r["rel_us"] is not None:
            jrel[r["job"]] = min(jrel.get(r["job"], 1e18), float(r["rel_us"]) / 1000.0)
    preds = collections.defaultdict(list)
    for e in spec.get("edges", []):
        preds[e["to"]].append((e["from"], int(e.get("lag", 0) or 0)))
    fac = collections.defaultdict(lambda: 1.0)
    seenf = set()
    pairs = {}
    for it in range(iters):
        free = [0.0] * 8
        jend, s_, e_ = {}, {}, {}
        for r in rows:
            t = r["s0"]
            for h in r["harts"]:
                t = max(t, free[h])
            if r["job"] in jend:
                t = max(t, jend[r["job"]])
            if r["g"] == 0 and r["net"]:
                for (pn, lag) in preds.get(r["net"], []):
                    pe = jend.get(pn if (pn in nets and not nets[pn].get("period")) else f"{pn}{r['inst'] - lag}")
                    if pe is not None and r["inst"] - lag >= 0:
                        t = max(t, pe)
            d = r["d0"] * fac[r["job"]]
            s_[r["key"]], e_[r["key"]] = t, t + d
            for h in r["harts"]:
                free[h] = t + d
            jend[r["job"]] = t + d
        # overlaps per job (summed over its dispatches) -> co-runner sets -> factors
        byh = collections.defaultdict(list)
        for r in rows:
            for h in r["harts"]:
                byh[h].append((s_[r["key"]], e_[r["key"]], r))
        ex = collections.Counter()
        ov = collections.defaultdict(collections.Counter)
        for r in rows:
            a, b = s_[r["key"]], e_[r["key"]]
            ex[r["job"]] += b - a
            cl = set(range(4)) if r["harts"][0] < 4 else set(range(4, 8))
            seen = {}
            for h in range(8):
                if h in r["harts"]:
                    continue
                side = "same" if h in cl else "other"
                for (s2, e2, r2) in byh[h]:
                    if r2["net"] == r["net"] or s2 >= b or e2 <= a:
                        continue
                    o = min(b, e2) - max(a, s2)
                    kk = (side, r2["net"], r2["key"])
                    seen[kk] = max(seen.get(kk, 0.0), o)
            for (side, n2, _), o in seen.items():
                ov[r["job"]][(side, n2)] += o
        changed = False
        newpairs = {}
        for j, C in ov.items():
            thr = OVL * ex[j]
            same = {n for (sd, n), o in C.items() if sd == "same" and o >= thr}
            other = {n for (sd, n), o in C.items() if sd == "other" and o >= thr}
            n = _net_of(j, names)
            f = factor(table, n, same, other, key)
            if j not in seenf or f > fac[j] + 1e-9:      # first pass sets it (may be < 1); then factors only grow
                if abs(f - fac[j]) > 1e-9:
                    changed = True
                fac[j] = f if j not in seenf else max(fac[j], f)
                seenf.add(j)
            newpairs[j] = (sorted(same), sorted(other))
        pairs = newpairs
        if not changed:
            break
    return {"start": s_, "end": e_, "factor": dict(fac), "pairs": pairs, "rows": rows, "iters": it + 1}


def check(dispatches, spec, table, cap=0.91, stu_margin_ms=3.0, prop=None):
    """prop 'p50' (default, XPURT_PAIR_PROP): the replay propagates every job at its pairing's p50 factor and each job's
    own end is checked at its p95 factor (one job at its tail at a time); 'p95': every job at p95 (all tails at once)"""
    prop = prop or os.environ.get("XPURT_PAIR_PROP", "p50")
    R = retime(dispatches, spec, table, key="factor" if prop == "p95" else "factor_p50")
    if prop != "p95":           # own end at the p95 factor of the pairing found in the p50 replay
        names = sorted(spec["networks"], key=len, reverse=True)
        f95 = {j: factor(table, _net_of(j, names), set(sm), set(ot)) for j, (sm, ot) in R["pairs"].items()}
        last = {}
        for r in R["rows"]:
            last[r["job"]] = r
        for j, r in last.items():
            f50 = R["factor"].get(j, 1.0)
            if j in f95 and f50 > 0:
                k = r["key"]
                jex = sum(R["end"][x["key"]] - R["start"][x["key"]] for x in R["rows"] if x["job"] == j)
                R["end"][k] = R["end"][k] + jex * (f95[j] / f50 - 1.0)
        R["factor"] = f95
    nets = spec["networks"]
    H = float(spec["hyperperiod_ms"])
    jend, jfirst = {}, {}
    busy, busy0 = collections.Counter(), collections.Counter()
    rel_us = {}
    for r in R["rows"]:
        k = r["key"]
        jend[r["job"]] = max(jend.get(r["job"], 0.0), R["end"][k])
        for h in r["harts"]:
            busy[h] += R["end"][k] - R["start"][k]
            busy0[h] += r["d0"]
        if r["rel_us"] is not None:
            rel_us[r["job"]] = min(rel_us.get(r["job"], 1e18), float(r["rel_us"]) / 1000.0)
    late = []
    for r in R["rows"]:
        j = r["job"]
        if j in jfirst or not r["net"]:
            continue
        jfirst[j] = True
        P = float(nets[r["net"]].get("period") or H)
        W = float(nets[r["net"]].get("window_duration") or P)
        ph = nets[r["net"]].get("phase", nets[r["net"]].get("start_time", 0.0))
        rel = rel_us.get(j, float(ph or 0.0) + r["inst"] * P)
        # k1-optab t9: XPURT_PAIR_SUP_MARGIN_MS = the support net's check margin (negative when it is planned early by the same
        # amount, as the student's: the accepted end stays the real window end)
        m = stu_margin_ms if r["net"].startswith("stu") else (float(os.environ.get("XPURT_PAIR_SUP_MARGIN_MS", "0"))
                                                             if r["net"].startswith("sup") else 0.0)
        if jend[j] > rel + W - m + 1e-6:
            late.append({"job": j, "net": r["net"], "cl": "C" if r["harts"][0] < 4 else "E", "end": round(jend[j], 3), "deadline": round(rel + W, 3), "margin": m,
                         "factor": round(R["factor"].get(j, 1.0), 3), "pairs": R["pairs"].get(j)})
    # k1-gran [D]: the cap stays a bound on the PLANNED (board-safe) busy time, as without pair factors; the inflated
    # busy time is reported, not capped (the factors are timing, the cap is the saturation guard it always was)
    util0 = {h: round(busy0[h] / H, 4) for h in range(8)}
    util = {h: round(busy[h] / H, 4) for h in range(8)}
    over = [h for h, u in util0.items() if u > cap + 1e-9]
    inflated = collections.Counter()
    for j, f in R["factor"].items():
        if abs(f - 1.0) > 1e-9:
            n = _net_of(j, sorted(nets, key=len, reverse=True))
            same, other = R["pairs"].get(j, ([], []))
            inflated[f"{n} x{f:.3f} ({'+'.join(same) or '-'} | {'+'.join(other) or '-'})"] += 1
    span = max(R["end"].values()) if R["end"] else 0.0
    return {"ok": not late and not over and span <= H + 1e-6, "late": late, "n_late": len(late),
            "n_late_past_deadline": sum(1 for x in late if x["end"] > x["deadline"] + 1e-6), "util": util0,
            "util_inflated": util,
            "over_cap": over, "span_ms": round(span, 3), "inflated": dict(inflated), "iters": R["iters"],
            "stu_margin_ms": stu_margin_ms, "prop": prop}


def collisions(res):
    """victim network -> {cluster side -> co-runner -> count} over the inflated jobs of a check() result"""
    out = collections.defaultdict(collections.Counter)
    for k, c in res["inflated"].items():
        out[k.split(" ")[0]][k] += c
    return {k: dict(v) for k, v in out.items()}


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="pair-factor check of a solved K1 schedule")
    ap.add_argument("sched")
    ap.add_argument("spec")
    ap.add_argument("--table", default=None)
    ap.add_argument("--cap", type=float, default=0.91)
    ap.add_argument("--prop", default=None, help="p50 (default) | p95")
    ap.add_argument("--stu-margin-ms", type=float, default=float(os.environ.get("XPURT_PAIR_STU_MARGIN_MS", 3.0)))
    a = ap.parse_args()
    S = json.load(open(a.sched))
    sp = json.load(open(a.spec))
    r = check(S["dispatches"], sp, load(a.table), a.cap, a.stu_margin_ms, a.prop)
    r["late"] = r["late"][:30]
    print(json.dumps(r, indent=1))
