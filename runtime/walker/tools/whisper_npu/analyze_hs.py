#!/usr/bin/env python3
"""whisper-npu (copy of vq-rt-gantt-hs analyze.py; tables from TABDIR, default W/tabs/rt_npu; the ASR = asrn mel + decode
records and the wenc NPU groups; command latency from the EOU detection as before). vq-rt-gantt-hs: per-entry records, deadline misses, sheds, utilisation per device per phase, navigation response,
command latency and switch lags of one arm's high-rate mode run (walker traces RUN/ARM.<table>.csv + ARM.log MODEEP lines).
  analyze.py RUN ARM -> RUN/ARM_records.json, RUN/ARM_metrics.json
A job is shed when one of its records has status 2 (the Q566 walker's shed decision; its later groups are skipped, status 1).
A job misses when it was not shed and its last group ended after epoch base + its deadline. Deadline jobs: student 20 ms,
MPC 20 ms, VAD 25 ms, map 100 ms, navigation (ViPlanner end within its period), support net (its period). Parser, ASR and
grounding have no deadline (command latency is reported; parser sheds are counted)."""
import collections, csv, json, os, re, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import xw_table as xt  # noqa: E402
from common import W  # noqa: E402

RUN, ARM = sys.argv[1], sys.argv[2]
TD = os.environ.get("TABDIR", f"{W}/tabs/rt_npu")
SC = json.load(open(f"{TD}/scenario.json"))
TABS = [xt.read_table(f"{TD}/{t}.table") for t in SC["tables"]]
base, mode = {}, {}
for l in open(f"{RUN}/{ARM}.log"):
    m = re.match(r"MODEEP (\d+) mode=(\d+) base_ns=(\d+) latch_ns=(\d+)", l)
    if m:
        g = int(m[1]); mode[g] = int(m[2]); base[g] = int(m[3])
DLN = {"stu", "mpc", "vad", "map", "vipl", "sup"}
recs, t0 = [], None
for ti, T in enumerate(TABS):
    p = f"{RUN}/{ARM}.{ti}.csv"
    if not os.path.exists(p):
        continue
    E = {e["id"]: e for e in T["ents"]}
    last = {}
    for e in T["ents"]:
        k = (e["node"], e["inst"])
        last[k] = max(last.get(k, -1), e["group"])
    for r in csv.DictReader(open(p)):
        t0 = int(r["t0_ns"])
        e = E[int(r["entry"])]
        g = int(r["epoch"])
        nm = T["nodes"][e["node"]]["name"]
        b = base[g]
        s, en = int(r["start_ns"]), int(r["end_ns"])
        recs.append(dict(t=ti, tab=SC["tables"][ti], ep=g, node=nm, inst=e["inst"], grp=e["group"],
                         last=e["group"] == last[(e["node"], e["inst"])], cpus=e["cpus"], s=(s - t0) / 1e9, e=(en - t0) / 1e9,
                         rel=(b + e["rel"] * 1e6 - t0) / 1e9, dl=(b + e["dl"] * 1e6 - t0) / 1e9, status=int(r["status"]),
                         miss=False, shed=int(r["status"]) == 2))
recs.sort(key=lambda r: r["s"])
jobs = collections.defaultdict(list)
for r in recs:
    jobs[(r["ep"], r["t"], r["node"], r["inst"])].append(r)
w = SC["world"]
END = w["end"]
CMD_END = 15.0
PH = [("easy 1", 0.0, w["veg"][0]), ("vegetation", *w["veg"]), ("easy 2", w["veg"][1], w["people"][0]), ("people", *w["people"]),
      ("easy 3", w["people"][1], w["gap"][0]), ("gap", *w["gap"]), ("easy 4 + utterance", w["gap"][1], w["eou_detect"]),
      ("command", w["eou_detect"], CMD_END), ("easy 5", CMD_END, END)]


def phase_of(t):
    return next((p for p, a, b in PH if a <= t < b), PH[-1][0])


njobs, miss, shed = collections.Counter(), collections.defaultdict(collections.Counter), collections.defaultdict(collections.Counter)
nav = collections.defaultdict(list)
JOBS = []
for k, rs in jobs.items():
    nm = k[2]
    ph = phase_of(rs[0]["rel"])
    is_shed = any(r["shed"] for r in rs)
    lst = [r for r in rs if r["last"]]
    if is_shed:
        shed[ph][nm] += 1
    if nm in DLN and lst:
        njobs[nm] += 1
        L = lst[0]
        if not is_shed and L["status"] == 0 and L["e"] > L["dl"] + 1e-9:
            L["miss"] = True
            miss[ph][nm] += 1
        if nm == "vipl" and not is_shed and L["status"] == 0:
            nav[ph].append((L["e"] - L["rel"]) * 1e3)
    JOBS.append({"node": nm, "ph": ph, "shed": is_shed, "t": min(r["s"] for r in rs)})
LANES = [f"cpu{i}" for i in range(6)] + ["GPU", "NPU"]
busy = collections.defaultdict(list)
for r in recs:
    if r["status"]:
        continue
    ls = ["NPU"] if 16 in r["cpus"] else [f"cpu{c}" for c in r["cpus"]]
    if r["node"] == "mpc":
        ls = ls + ["GPU"]          # the split form: CPU half on the A78C team + GPU half (proxy on CPU 6)
    for l in ls:
        busy[l].append((r["s"], r["e"]))


def util(l, a, b):
    iv = sorted((max(s, a), min(e, b)) for s, e in busy[l] if e > a and s < b)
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
    return tot / (b - a)


def pct(v, q):
    v = sorted(v)
    return round(v[min(len(v) - 1, int(q * len(v)))], 1) if v else None


U = {p: {l: round(100 * util(l, a, b), 1) for l in LANES} for p, a, b in PH}
ev = {}
for r in recs:
    if r["status"]:
        continue
    if r["node"] in ("asr", "wenc"):           # whisper-npu: mel + decode (asr) and the encoder groups (wenc)
        ev[r["node"] + "_start"] = min(ev.get(r["node"] + "_start", 1e9), r["s"]); ev[r["node"] + "_end"] = max(ev.get(r["node"] + "_end", 0), r["e"])
    if r["node"] in ("q", "qh"):
        ev["parser_start"] = min(ev.get("parser_start", 1e9), r["s"]); ev["parser_end"] = max(ev.get("parser_end", 0), r["e"])
    if r["node"] == "gnd":
        ev["grounding_start"] = min(ev.get("grounding_start", 1e9), r["s"]); ev["grounding_end"] = max(ev.get("grounding_end", 0), r["e"])
cmd = {k: round((v - w["eou_detect"]) * 1e3, 1) for k, v in ev.items()}
cmd["latency_from_eou_detect_ms"] = cmd.get("grounding_end")
cmd["latency_from_speech_end_ms"] = round((ev["grounding_end"] - w["speech_end"]) * 1e3, 1) if "grounding_end" in ev else None
cmd["parser_jobs_shed"] = sum(1 for j in JOBS if j["node"] in ("q", "qh") and j["shed"])
cmd["grounding_shed"] = any(j["shed"] for j in JOBS if j["node"] == "gnd")
# switches (epoch, table, time) and per-arrival lags: switch time vs arrival, first output of the phase's mode
switches = [(g, SC["tables"][mode[g]], round((base[g] - t0) / 1e9, 3)) for g in sorted(mode) if g == 0 or mode[g] != mode[g - 1]]
lag = {}
for ph, arr, tabs, node in (("vegetation", w["veg"][0], ("V", "Vn"), "sup"), ("people", w["people"][0], ("P", "Pn"), "vipl"),
                            ("gap", w["gap"][0], ("G",), "mpc")):
    sw = [t for g, tb, t in switches if tb in tabs]
    xs = [r for r in recs if r["node"] == node and r["last"] and r["status"] == 0 and r["tab"] in tabs]
    if sw and xs:
        first = min(xs, key=lambda r: r["e"])
        d = sorted(r["e"] - r["s"] for r in xs)
        lag[ph] = {"switch_vs_arrival_ms": round((sw[0] - arr) * 1e3, 1), "first_output_vs_arrival_ms": round((first["e"] - arr) * 1e3, 1),
                   "first_job_ms": round((first["e"] - first["s"]) * 1e3, 2), "median_job_ms": round(d[len(d) // 2] * 1e3, 2),
                   "node": node}
M = {"arm": ARM, "phases": PH, "util_pct": U, "jobs": dict(njobs), "misses_by_phase": {k: dict(v) for k, v in miss.items()},
     "shed_by_phase": {k: dict(v) for k, v in shed.items()},
     "misses": dict(sum((miss[p] for p in miss), collections.Counter())), "shed": dict(sum((shed[p] for p in shed), collections.Counter())),
     "nav_response_ms": {p: {"p50": pct(v, 0.5), "p99": pct(v, 0.99), "n": len(v)} for p, v in nav.items()},
     "command": cmd, "switch_lag": lag, "switches": switches, "records": len(recs)}
pl = open(f"{RUN}/{ARM}.log").read()
for k in ("POWER", "HTPBUSY", "GMPCSTAT", "MODEPREWARM"):
    m = re.search(rf"^{k} .*$", pl, re.M)
    if m:
        M[k] = m[0]
M["SHED_lines"] = [l for l in pl.splitlines() if l.startswith("SHED ") and not re.search(r"shed_jobs=0 shed_protect=0", l)]
json.dump(recs, open(f"{RUN}/{ARM}_records.json", "w"))
json.dump(M, open(f"{RUN}/{ARM}_metrics.json", "w"), indent=1)
print(json.dumps({k: v for k, v in M.items() if k not in ("phases",)}, indent=1))
