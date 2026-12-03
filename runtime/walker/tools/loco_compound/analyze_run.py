#!/usr/bin/env python3
"""loco-compound phase 2: one board scenario run -> per-phase busy per machine, deadline misses and sheds per node, measured
command latency (end-of-utterance detection = the command table's start -> grounding end), MPC plan gaps, student /
perception / support responses, switch lags, and measured power per phase (INA232 time series minus the walker's idle) next
to the modelled per-mode power of the plan.
  analyze_run.py RUNDIR TAG ARM -> RUNDIR/TAG_metrics.json, RUNDIR/TAG_records.json (the gantt.py record format)
Deadlines (as vq-rt-gantt): a job misses when its last group ends after epoch base + the entry's deadline; counted for the
student, MPC (split or GPU), VAD, map, perception (ViPlanner's last group) and support net. Trace status 2 = shed."""
import bisect, collections, csv, json, os, re, statistics, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import xw_table as xt  # noqa: E402

W = "/scratch2/dima/loco_compound/board"
RUN, TAG, ARM = sys.argv[1:4]
VAR = os.environ.get("LC_VARIANT", "")            # "" (phase 1 / 2) or "_r2" (phase 3)
PAR = json.load(open(f"{W}/results/params{VAR}.json"))["arms"][ARM]
TABN = [os.path.basename(t) for t in open(f"{W}/tabs{VAR}/{ARM}/list.txt").read().split()]
TABS = [xt.read_table(f"{W}/tabs{VAR}/{ARM}/{t}") for t in TABN]
MODEOF = {"E.table": "E", "V.table": "V", "X.table": "X", "C.table": "X+C", "C_asr.table": "X+C asr", "C_parse.table": "X+C parse"}
log = open(f"{RUN}/{TAG}.log").read()
base, mode = {}, {}
for m in re.finditer(r"MODEEP (\d+) mode=(\d+) base_ns=(\d+)", log):
    base[int(m[1])] = int(m[3]); mode[int(m[1])] = int(m[2])
pw = re.search(r"POWER idle_W=([\d.]+) window_W=([\d.]+) above_idle_W=([-\d.]+)", log)
idle = float(pw[1]) if pw else None
DLN = {"stu", "mpc", "mpcg", "vad", "map", "vipl", "sup"}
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
        nm = n["name"]
        b = base[g]
        s, en = int(r["start_ns"]), int(r["end_ns"])
        lastg = e["group"] == last[(e["node"], e["inst"])]
        dl = b + e["dl"] * 1e6
        st = int(r["status"])
        recs.append(dict(t=ti, tab=TABN[ti], ep=g, node=nm, model=n["model"], inst=e["inst"], grp=e["group"], last=lastg,
                         cpus=e["cpus"], s=(s - t0) / 1e9, e=(en - t0) / 1e9, rel=(b + e["rel"] * 1e6 - t0) / 1e9,
                         fb=(b - t0) / 1e9, dl=(dl - t0) / 1e9, status=st,
                         miss=bool(nm in DLN and lastg and st != 2 and en > dl)))
recs.sort(key=lambda r: r["s"])
# phases from the actual mode epochs
eps = sorted(base)
ph = []
for g in eps:
    if g == 0 or mode[g] != mode[g - 1]:
        ph.append([MODEOF[TABN[mode[g]]], (base[g] - t0) / 1e9, None])
end_t = max(r["e"] for r in recs)
for i in range(len(ph)):
    ph[i][2] = ph[i + 1][1] if i + 1 < len(ph) else round(end_t, 3)
# a phase key per occurrence (E1, V, X1, X+C, X2, E2)
cnt = collections.Counter()
for p in ph:
    cnt[p[0]] += 1
    p.append(p[0] + (str(cnt[p[0]]) if p[0] in ("E", "X") else ""))
LANES = ["A78C", "GPU", "NPU", "A55 4", "A55 5"]


def lanes(r):
    c = r["cpus"]
    if 16 in c:
        return ["NPU"]
    if 18 in c:
        return ["GPU"]
    out = []
    if any(x < 4 for x in c):
        out.append("A78C")
    out += [f"A55 {x}" for x in c if x >= 4]
    if r["model"].endswith("@S"):
        out.append("GPU")
    return out


busy = collections.defaultdict(list)
for r in recs:
    if r["status"] == 2:
        continue
    for l in lanes(r):
        busy[l].append((r["s"], r["e"]))
for l in busy:
    busy[l].sort()


def util(l, a, b):
    iv = [(max(s, a), min(e, b)) for s, e in busy[l] if e > a and s < b]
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


def win_max(l, a, b, w=0.1):
    k, best = a, 0.0
    while k + w <= b + 1e-9:
        best = max(best, util(l, k, k + w))
        k += w
    return best


# power time series
ps = []
if os.path.exists(f"{RUN}/{TAG}.psamp.csv"):
    for r in csv.DictReader(open(f"{RUN}/{TAG}.psamp.csv")):
        if r["power_uW"]:
            ps.append(((int(r["t_ns"]) - t0) / 1e9, int(r["power_uW"]) / 1e6))
pst = [x[0] for x in ps]


def pmean(a, b):
    i, j = bisect.bisect_left(pst, a), bisect.bisect_right(pst, b)
    v = [x[1] for x in ps[i:j]]
    return (statistics.mean(v) - idle) if v and idle is not None else None


PM = {}
for m, r in PAR["modes"].items():
    PM[m] = r["power_W_above_idle"]
phases = []
for m, a, b, key in ph:
    rr = [r for r in recs if a <= r["rel"] < b]
    miss = collections.Counter(r["node"] for r in rr if r["miss"])
    shed = collections.Counter(r["node"] for r in rr if r["status"] == 2)
    jobs = collections.Counter(r["node"] for r in rr if r["last"] and r["node"] in DLN)
    stu = sorted((r["e"] - r["rel"]) * 1e3 for r in rr if r["node"] == "stu" and r["last"] and r["status"] != 2)
    per = sorted((r["e"] - r["rel"]) * 1e3 for r in rr                # release = the camera frame (periodic, or the composite's
                 if r["node"] == "vipl" and r["last"] and r["status"] != 2)  # frame offset for a once-per-frame chain)
    sup = sorted((r["e"] - r["rel"]) * 1e3 for r in rr if r["node"] == "sup" and r["last"] and r["status"] != 2)
    mp = sorted((r["e"] - r["s"]) * 1e3 for r in rr if r["node"] in ("mpc", "mpcg") and r["last"] and r["status"] != 2)
    q = lambda v, f: round(v[min(len(v) - 1, int(f * len(v)))], 2) if v else None
    mkey = "X+C" if m.startswith("X+C") else m
    phases.append({"phase": key, "mode": m, "t0": round(a, 3), "t1": round(b, 3),
                   "busy": {l: round(util(l, a, b), 3) for l in LANES},
                   "busy_100ms_max": {l: round(win_max(l, a, b), 3) for l in ("NPU", "A78C", "GPU")} if b - a >= 0.1 else {},
                   "jobs": dict(jobs), "misses": dict(miss), "sheds": dict(shed),
                   "student_resp_ms": {"p50": q(stu, .5), "p99": q(stu, .99), "max": stu[-1] if stu else None},
                   "perception_resp_ms": {"p50": q(per, .5), "max": per[-1] if per else None},
                   "support_resp_ms": {"p50": q(sup, .5), "max": sup[-1] if sup else None},
                   "mpc_plan_ms": {"p50": q(mp, .5), "p99": q(mp, .99), "max": mp[-1] if mp else None},
                   "power_meas_W": None if pmean(a, b) is None else round(pmean(a, b), 3),
                   "power_model_W": PM.get(mkey)})
# command
C = [p for p in ph if p[0].startswith("X+C")]
cmd = {}
if C:
    eou = C[0][1]
    ev = collections.defaultdict(list)
    for r in recs:
        if r["node"] in ("asr", "q", "qh", "gnd"):
            ev[r["node"]].append(r)
    a = ev.get("asr", [])
    cmd["eou_detect_s"] = round(eou, 3)
    if a:
        cmd["asr_status"] = a[0]["status"]
        cmd["asr_start_ms"] = round((a[0]["s"] - eou) * 1e3, 1)
        cmd["asr_end_ms"] = round((a[0]["e"] - eou) * 1e3, 1)
        cmd["asr_ms"] = round((a[0]["e"] - a[0]["s"]) * 1e3, 1)
    qq = [r for r in ev.get("q", []) + ev.get("qh", []) if r["status"] != 2]
    if qq:
        cmd["parser_start_ms"] = round((min(r["s"] for r in qq) - eou) * 1e3, 1)
        cmd["parser_end_ms"] = round((max(r["e"] for r in qq) - eou) * 1e3, 1)
        cmd["parser_busy_ms"] = round(sum(r["e"] - r["s"] for r in qq) * 1e3, 1)
        cmd["parser_calls_run"] = len(qq)
    gg = [r for r in ev.get("gnd", []) if r["status"] != 2]
    if gg:
        cmd["goal_ms"] = round((max(r["e"] for r in gg) - eou) * 1e3, 1)
    cmd["planned_goal_ms"] = PAR["modes"]["X+C"]["command_latency_ms"]
    cmd["shed_chain_jobs"] = sum(1 for k in ("asr", "q", "qh", "gnd") for r in ev.get(k, []) if r["status"] == 2)
# MPC plan gaps (ends of executed MPC jobs, split or GPU), whole run and around the command
me = sorted(r["e"] for r in recs if r["node"] in ("mpc", "mpcg") and r["last"] and r["status"] != 2)
gaps = [(b - a, a, b) for a, b in zip(me, me[1:])]
mpcgap = {}
if gaps:
    g = max(gaps)
    mpcgap = {"max_gap_ms": round(g[0] * 1e3, 1), "at_s": round(g[1], 3),
              "gaps_over_25ms": sum(1 for x in gaps if x[0] > 0.025),
              "mpc_jobs_shed": sum(1 for r in recs if r["node"] in ("mpc", "mpcg") and r["status"] == 2),
              "mpc_jobs_missed": sum(1 for r in recs if r["node"] in ("mpc", "mpcg") and r["miss"])}
    if C:
        cg = [x for x in gaps if C[0][1] - 0.05 <= x[2] and x[1] <= C[-1][2] + 0.05]
        if cg:
            mpcgap["max_gap_in_command_ms"] = round(max(cg)[0] * 1e3, 1)
# switch lags: X arrival (world 9.0 s) -> first support net / MPC output after the switch into X
lag = {}
xs = [p for p in ph if p[0] == "X"]
if xs:
    sx = xs[0][1]
    for nm in ("sup", "mpc", "mpcg"):
        o = [r for r in recs if r["node"] == nm and r["last"] and r["status"] != 2 and r["rel"] >= sx - 1e-6 and r["tab"] == "X.table"]
        if o:
            f = min(o, key=lambda r: r["e"])
            lag[nm] = {"switch_s": round(sx, 3), "first_output_after_arrival_ms": round((f["e"] - 9.0) * 1e3, 1),
                       "first_job_ms": round((f["e"] - f["s"]) * 1e3, 2)}
tot = collections.Counter(r["node"] for r in recs if r["miss"])
tsh = collections.Counter(r["node"] for r in recs if r["status"] == 2)
M = {"tag": TAG, "arm": ARM, "label": "PRELIMINARY, one 30 s board run", "idle_W": idle,
     "window_above_idle_W": float(pw[3]) if pw else None, "phases": phases, "misses_total": dict(tot), "sheds_total": dict(tsh),
     "command": cmd, "mpc_gaps": mpcgap, "switch_lag": lag,
     "switches": [(g, TABN[mode[g]], round((base[g] - t0) / 1e9, 3)) for g in eps if g == 0 or mode[g] != mode[g - 1]]}
for k in ("HTPBUSY", "GMPCSTAT", "MODEPREWARM"):
    m = re.search(rf"^{k} .*$", log, re.M)
    if m:
        M[k] = m[0]
json.dump(M, open(f"{RUN}/{TAG}_metrics.json", "w"), indent=1)
gr = [dict(r, node={"mpcg": "mpc", "clip": "clips"}.get(r["node"], r["node"])) for r in recs]
json.dump(gr, open(f"{RUN}/{TAG}_records.json", "w"))
print(json.dumps({k: v for k, v in M.items() if k != "phases"}, indent=1))
for p in phases:
    print(p["phase"], p["t0"], p["t1"], "busy", p["busy"], "100ms", p["busy_100ms_max"], "miss", p["misses"], "shed", p["sheds"],
          "stu", p["student_resp_ms"], "perc", p["perception_resp_ms"], "mpc", p["mpc_plan_ms"], "P", p["power_meas_W"], "/", p["power_model_W"])
