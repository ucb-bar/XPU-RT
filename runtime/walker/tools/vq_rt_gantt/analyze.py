#!/usr/bin/env python3
"""vq-rt-gantt: per-entry records, deadline misses, utilisation per device per phase, command latency and switch lags of one
arm's mode run (walker traces out/run/ARM.<table>.csv + ARM.log MODEEP lines).
  analyze.py RUNDIR ARM -> RUNDIR/ARM_records.json, RUNDIR/ARM_metrics.json
Deadlines: release = epoch base + the entry's planned release (roots: the gate); a job misses when its end is after
epoch base + the entry's deadline. Counted per job (the last group of a job): student 20 ms, MPC 20 ms, VAD 25 ms, map 100 ms,
perception frame (ViPlanner end within its 100 ms frame), support net 100 ms. Parser / ASR / grounding have no deadline
(command latency is reported instead)."""
import collections, csv, json, os, re, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import xw_table as xt  # noqa: E402
from common import W  # noqa: E402

RUN, ARM = sys.argv[1], sys.argv[2]
SC = json.load(open(f"{W}/tabs/rt/scenario.json"))
TABS = [xt.read_table(f"{W}/tabs/rt/{t}.table") for t in SC["tables"]]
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
        lastg = e["group"] == last[(e["node"], e["inst"])]
        dl = b + e["dl"] * 1e6
        miss = bool(nm in DLN and lastg and en > dl)
        recs.append(dict(t=ti, tab=SC["tables"][ti], ep=g, node=nm, inst=e["inst"], grp=e["group"], last=lastg, cpus=e["cpus"],
                         s=(s - t0) / 1e9, e=(en - t0) / 1e9, rel=(b + e["rel"] * 1e6 - t0) / 1e9, dl=(dl - t0) / 1e9,
                         miss=miss, status=int(r["status"])))
recs.sort(key=lambda r: r["s"])
END = SC["world"]["end"]
w = SC["world"]
PH = [("easy 1", 0.0, w["veg"][0]), ("vegetation", w["veg"][0], w["veg"][1]), ("easy 2", w["veg"][1], w["gap"][0]),
      ("gap", w["gap"][0], w["gap"][1]), ("easy 3 + utterance", w["gap"][1], w["eou_detect"]),
      ("command", w["eou_detect"], 14.1), ("easy 4", 14.1, END)]


def lanes(c):
    return ["GPU" if x == 18 else "NPU" if x >= 16 else f"cpu{x}" for x in c] + (["GPU"] if False else [])


LANES = [f"cpu{i}" for i in range(6)] + ["GPU", "NPU"]
busy = collections.defaultdict(list)
for r in recs:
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


U = {p: {l: round(100 * util(l, a, b), 1) for l in LANES} for p, a, b in PH}
miss = collections.Counter(); njobs = collections.Counter(); missph = collections.defaultdict(collections.Counter)
for r in recs:
    if r["node"] in DLN and r["last"]:
        njobs[r["node"]] += 1
        if r["miss"]:
            miss[r["node"]] += 1
            ph = next(p for p, a, b in PH if a <= r["rel"] < b or (p == PH[-1][0]))
            missph[ph.strip()][r["node"]] += 1
# command: EOU detection -> grounding end (gnd node); stages
ev = {}
for r in recs:
    if r["node"] == "asr":
        ev["asr_start"], ev["asr_end"] = r["s"], r["e"]
    if r["node"] in ("q", "qh"):
        ev["parser_start"] = min(ev.get("parser_start", 1e9), r["s"]); ev["parser_end"] = max(ev.get("parser_end", 0), r["e"])
        ev["parser_busy_ms"] = ev.get("parser_busy_ms", 0) + (r["e"] - r["s"]) * 1e3
    if r["node"] == "gnd":
        ev["grounding_start"] = min(ev.get("grounding_start", 1e9), r["s"]); ev["grounding_end"] = max(ev.get("grounding_end", 0), r["e"])
cmd = {k: round((v - w["eou_detect"]) * 1e3, 1) if not k.endswith("_ms") else round(v, 1) for k, v in ev.items()}
cmd["latency_from_eou_detect_ms"] = cmd.get("grounding_end")
cmd["latency_from_speech_end_ms"] = round((ev["grounding_end"] - w["speech_end"]) * 1e3, 1) if "grounding_end" in ev else None
# phase switch lags: world arrival -> first support net / MPC output; first-job vs steady durations
lag = {}
for nm, a in (("sup", w["veg"][0]), ("mpc", w["gap"][0])):
    xs = [r for r in recs if r["node"] == nm and r["last"]]
    if xs:
        first = min(xs, key=lambda r: r["e"])
        d = sorted(r["e"] - r["s"] for r in xs)
        lag[nm] = {"first_output_after_arrival_ms": round((first["e"] - a) * 1e3, 1), "first_job_ms": round((first["e"] - first["s"]) * 1e3, 2),
                   "median_job_ms": round(d[len(d) // 2] * 1e3, 2), "first_release_vs_arrival_ms": round((first["rel"] - a) * 1e3, 1),
                   "n": len(xs)}
switches = [(g, mode[g]) for g in sorted(mode) if g == 0 or mode[g] != mode[g - 1]]
M = {"arm": ARM, "phases": [(p.strip(), a, b) for p, a, b in PH], "util_pct": {p.strip(): u for p, u in U.items()},
     "misses": dict(miss), "jobs": dict(njobs), "misses_by_phase": {k: dict(v) for k, v in missph.items()}, "command": cmd,
     "switch_lag": lag, "switches": [(g, SC["tables"][m], round((base[g] - t0) / 1e9, 3)) for g, m in switches],
     "records": len(recs)}
pl = open(f"{RUN}/{ARM}.log").read()
for k in ("POWER", "HTPBUSY", "GMPCSTAT"):
    m = re.search(rf"^{k} .*$", pl, re.M)
    if m:
        M[k] = m[0]
json.dump(recs, open(f"{RUN}/{ARM}_records.json", "w"))
json.dump(M, open(f"{RUN}/{ARM}_metrics.json", "w"), indent=1)
print(json.dumps({k: v for k, v in M.items() if k != "phases"}, indent=1))
