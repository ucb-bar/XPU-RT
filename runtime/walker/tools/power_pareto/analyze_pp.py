#!/usr/bin/env python3
"""power-pareto (copy of case-tables analyze_case.py, paths to power_pareto/stage/tabs): one board run of a set (mk_runs.py) -> per-phase measured timings (the values the case runner replays),
deadline misses, sheds, failed events, command latency and board power.
  analyze_case.py RUNDIR TAG SET -> RUNDIR/TAG_metrics.json
Phases from the run's mode sequence (seq.json), epoch ranges by count. Per phase: perception response (navigation frame
release -> ViPlanner's last group end), support-net response (release -> end), student response, MPC plan time (start ->
end of the MPC's last group) and MPC response (release -> end), p50 / p99 / max; NPU / A78C / GPU busy and the worst
100 ms NPU window; misses (last group ends after epoch base + deadline; student, MPC, VAD, map, perception, support), sheds
(trace status 2) and failed event work (status 4); board power = INA232 mean over the phase (whole board, W).
Command (+C phases): end-of-utterance detection = the composite's start; ASR end, parser end and goal (grounding end) in ms
after it, chain sheds / failures; EVENT / EVENTFAIL lines of the walker log."""
import bisect, collections, csv, json, os, re, statistics, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, "/scratch2/dima/power_pareto/XPU-RT/runtime/walker/tools")
import xw_table as xt  # noqa: E402

V = "/scratch2/dima/power_pareto"
RUN, TAG, SET = sys.argv[1:4]
S = json.load(open(f"{V}/stage/tabs/{SET}/seq.json"))
TABS = [xt.read_table(f"{V}/stage/tabs/{SET}/{t}") for t in S["tables"]]
log = open(f"{RUN}/{TAG}.log").read()
_im = re.search(r"POWER idle_W=([\d.]+)", log)
IDLE = float(_im[1]) if _im else None
base, mode = {}, {}
for m in re.finditer(r"MODEEP (\d+) mode=(\d+) base_ns=(\d+)", log):
    base[int(m[1])] = int(m[3]); mode[int(m[1])] = int(m[2])
DLN = {"stu", "mpc", "mpcg", "vad", "map", "vipl", "sup"}
CHAIN = {"asr", "wenc", "q", "qh", "gnd"}
recs, t0 = [], None
for ti, T in enumerate(TABS):
    p = f"{RUN}/{TAG}.{ti}.csv"
    if not os.path.exists(p):
        continue
    last = {}
    for e in T["ents"]:
        k = (e["node"], e["inst"])
        last[k] = max(last.get(k, -1), e["group"])
    E = {e["id"]: e for e in T["ents"]}
    for r in csv.DictReader(open(p)):
        t0 = int(r["t0_ns"])
        e = E[int(r["entry"])]
        g = int(r["epoch"])
        n = T["nodes"][e["node"]]
        b = base[g]
        s, en = int(r["start_ns"]), int(r["end_ns"])
        lastg = e["group"] == last[(e["node"], e["inst"])]
        st = int(r["status"])
        recs.append(dict(t=ti, ep=g, node=n["name"], inst=e["inst"], grp=e["group"], last=lastg, cpus=e["cpus"],
                         model=n["model"], s=(s - t0) / 1e9, e=(en - t0) / 1e9, rel=(b + e["rel"] * 1e6 - t0) / 1e9,
                         status=st, miss=bool(n["name"] in DLN and lastg and st not in (2, 4) and en > b + e["dl"] * 1e6)))
# phases: seq items in order, epochs by count
ph, g = [], 0
for item, (pm, pc) in zip(S["seq"].split(","), S["phases"]):
    ti, n = map(int, item.split(":"))
    eps = list(range(g, g + n)); g += n
    ok = [x for x in eps if x in base]
    if not ok:
        continue
    a = (base[ok[0]] - t0) / 1e9
    nx = g if g in base else None
    b_ = (base[nx] - t0) / 1e9 if nx is not None else max(r["e"] for r in recs)
    ph.append(dict(key=pm, cfg=pc, table=S["tables"][ti], eps=(eps[0], eps[-1]), t0=a, t1=b_))
ps = []
if os.path.exists(f"{RUN}/{TAG}.psamp.csv"):
    for r in csv.DictReader(open(f"{RUN}/{TAG}.psamp.csv")):
        if r["power_uW"]:
            ps.append(((int(r["t_ns"]) - t0) / 1e9, int(r["power_uW"]) / 1e6))
pst = [x[0] for x in ps]


def pmean(a, b):
    i, j = bisect.bisect_left(pst, a), bisect.bisect_right(pst, b)
    v = [x[1] for x in ps[i:j]]
    return round(statistics.mean(v), 3) if v else None


def lanes(r):
    c = r["cpus"]
    if 16 in c:
        return ["NPU"]
    if 18 in c:
        return ["GPU"]
    out = ["A78C"] if any(x < 4 for x in c) else []
    if r["model"].endswith("@S"):
        out.append("GPU")
    return out


def busy(rr, lane, a, b):
    iv = sorted((max(r["s"], a), min(r["e"], b)) for r in rr if lane in lanes(r) and r["status"] not in (2, 4) and r["e"] > a and r["s"] < b)
    tot, cs, ce = 0.0, None, None
    for s, e in iv:
        if cs is None or s > ce:
            if cs is not None:
                tot += ce - cs
            cs, ce = s, e
        else:
            ce = max(ce, e)
    if cs is not None:
        tot += ce - cs
    return tot / (b - a) if b > a else 0.0


def q(v, f):
    return round(v[min(len(v) - 1, int(f * len(v)))], 2) if v else None


def stats(v):
    v = sorted(v)
    return {"p50": q(v, .5), "p99": q(v, .99), "max": round(v[-1], 2) if v else None, "n": len(v)}


out = []
for p in ph:
    a, b = p["t0"], p["t1"]
    rr = [r for r in recs if p["eps"][0] <= r["ep"] <= p["eps"][1]]
    ok = lambda r, nm: r["node"] == nm and r["last"] and r["status"] not in (2, 4)  # noqa: E731
    d = {"phase": p["key"], "cfg": p["cfg"], "table": p["table"], "t0": round(a, 3), "t1": round(b, 3),
         "perception_resp_ms": stats([(r["e"] - r["rel"]) * 1e3 for r in rr if ok(r, "vipl")]),
         "support_resp_ms": stats([(r["e"] - r["rel"]) * 1e3 for r in rr if ok(r, "sup")]),
         "student_resp_ms": stats([(r["e"] - r["rel"]) * 1e3 for r in rr if ok(r, "stu")]),
         "mpc_plan_ms": stats([(r["e"] - r["s"]) * 1e3 for r in rr if r["node"] in ("mpc", "mpcg") and r["last"] and r["status"] not in (2, 4)]),
         "mpc_resp_ms": stats([(r["e"] - r["rel"]) * 1e3 for r in rr if r["node"] in ("mpc", "mpcg") and r["last"] and r["status"] not in (2, 4)]),
         "busy": {l: round(busy(rr, l, a, b), 3) for l in ("NPU", "A78C", "GPU")},
         "npu_100ms_max": round(max([busy(rr, "NPU", a + k * 0.1, a + (k + 1) * 0.1) for k in range(int((b - a) / 0.1))] or [0.0]), 3),
         "jobs": dict(collections.Counter(r["node"] for r in rr if r["last"] and r["node"] in DLN)),
         "misses": dict(collections.Counter(r["node"] for r in rr if r["miss"])),
         "sheds": dict(collections.Counter(r["node"] for r in rr if r["status"] == 2)),
         "failed": dict(collections.Counter(r["node"] for r in rr if r["status"] == 4)),
         "power_W": pmean(a, b), "power_above_idle_W": (round(pmean(a + 0.3, b) - IDLE, 3) if pmean(a + 0.3, b) is not None and IDLE else None)}
    if p["key"].endswith("C"):
        ch = [r for r in rr if r["node"] in CHAIN]
        c = {"eou_s": round(a, 3), "chain_sheds": sum(r["status"] == 2 for r in ch), "chain_failed": sum(r["status"] == 4 for r in ch)}
        for nm, k in (("asr", "asr_end_ms"), ("qh", "parser_end_ms"), ("gnd", "goal_ms")):
            v = [r["e"] for r in ch if r["node"] == nm and r["status"] not in (2, 4)]
            c[k] = round((max(v) - a) * 1e3, 1) if v else None
        w = [r for r in ch if r["node"] == "wenc" and r["status"] not in (2, 4)]
        c["asr_form"] = "npu" if w else ("cpu" if any(r["node"] == "asr" for r in ch) else None)
        d["command"] = c
    out.append(d)
M = {"tag": TAG, "set": SET, "members": S["members"], "phases": out,
     "misses_total": dict(collections.Counter(r["node"] for r in recs if r["miss"])),
     "sheds_total": dict(collections.Counter(r["node"] for r in recs if r["status"] == 2)),
     "failed_total": dict(collections.Counter(r["node"] for r in recs if r["status"] == 4)),
     "walker_lines": [ln for ln in log.splitlines() if re.match(r"^(RESULT|EVENT|EVENTFAIL|POWER|HTPBUSY|GMPCSTAT|DEFER|SHED)", ln)][:60]}
json.dump(M, open(f"{RUN}/{TAG}_metrics.json", "w"), indent=1)
for d in out:
    print(d["phase"], d["cfg"], "perc", d["perception_resp_ms"]["p50"], "sup", d["support_resp_ms"]["p50"], "stu p99", d["student_resp_ms"]["p99"],
          "mpc", d["mpc_plan_ms"]["p50"], "NPU", d["busy"]["NPU"], d["npu_100ms_max"], "miss", d["misses"], "shed", d["sheds"], "fail", d["failed"],
          "P", d["power_W"], "above idle", d["power_above_idle_W"], d.get("command", ""))
print("totals miss", M["misses_total"], "shed", M["sheds_total"], "failed", M["failed_total"])
