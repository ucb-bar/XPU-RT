#!/usr/bin/env python3
"""vq-power-budget: one scenario run -> per-phase measured power (INA232 time series between the walker's mode-epoch
bases, minus the walker's idle), whole-window power (walker POWER line), deadline misses per node and phase, command
latency (ASR start -> grounding end), next to the modelled per-mode power.
  analyze.py RUNDIR TAG TABDIR [ARMKEY] -> RUNDIR/TAG_metrics.json
Deadlines as vq-rt-gantt analyze.py: a job misses when its last group ends after epoch base + the entry's deadline; counted
for the student, MPC (split or GPU), VAD, map, perception frame (ViPlanner's last group) and support net."""
import collections, csv, json, os, re, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
import xw_table as xt  # noqa: E402

RUN, TAG, TD = sys.argv[1], sys.argv[2], sys.argv[3]
ARM = sys.argv[4] if len(sys.argv) > 4 else None
MODES = "EVGC"
TABS = [xt.read_table(f"{TD}/{m}.table") for m in MODES]
log = open(f"{RUN}/{TAG}.log").read()
base, mode = {}, {}
for m in re.finditer(r"MODEEP (\d+) mode=(\d+) base_ns=(\d+)", log):
    base[int(m[1])] = int(m[3]); mode[int(m[1])] = int(m[2])
pw = re.search(r"POWER idle_W=([\d.]+) window_W=([\d.]+) above_idle_W=([-\d.]+)", log)
idle = float(pw[1])
DLN = {"stu", "mpc", "mpcg", "vad", "map", "vipl", "sup"}
recs = []
t0 = None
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
        nm = T["nodes"][e["node"]]["name"]
        b = base[g]
        en = int(r["end_ns"])
        lastg = e["group"] == last[(e["node"], e["inst"])]
        miss = bool(nm in DLN and lastg and en > b + e["dl"] * 1e6)
        recs.append(dict(m=MODES[ti], ep=g, node=nm, s=(int(r["start_ns"]) - t0) / 1e9, e=(en - t0) / 1e9, last=lastg, miss=miss,
                         late_ms=(en - (b + e["dl"] * 1e6)) / 1e6 if miss else 0.0, status=int(r["status"])))
# phases = maximal runs of one mode
eps = sorted(base)
phases = []
for g in eps:
    if phases and phases[-1]["mode"] == MODES[mode[g]]:
        phases[-1]["eps"].append(g)
    else:
        phases.append({"mode": MODES[mode[g]], "eps": [g]})
end_ns = int(re.search(r"RESULT modes .* end_ns=(\d+)", log)[1])
for i, ph in enumerate(phases):
    a = base[ph["eps"][0]]
    b = base[phases[i + 1]["eps"][0]] if i + 1 < len(phases) else end_ns
    ph.update(t0=(a - t0) / 1e9, t1=(b - t0) / 1e9, a_ns=a, b_ns=b)
    del ph["eps"]
# power time series per phase (the sensor updates ~35 ms: the first / last 50 ms of a phase are dropped)
S = [(int(r["t_ns"]), int(r["power_uW"]) / 1e6) for r in csv.DictReader(open(f"{RUN}/{TAG}.psamp.csv"))]
fan = [int(r.get("fan_rpm", -1)) for r in csv.DictReader(open(f"{RUN}/{TAG}.psamp.csv"))]
for ph in phases:
    v = [p for t, p in S if ph["a_ns"] + 50e6 <= t <= ph["b_ns"] - 50e6]
    ph["P_meas_W"] = round(sum(v) / len(v) - idle, 3) if v else None
    ph["n"] = len(v)
    mm = collections.Counter(r["node"] for r in recs if r["miss"] and ph["t0"] <= r["e"] < ph["t1"])
    ph["misses"] = dict(mm)
win = [p for t, p in S if base[eps[0]] <= t <= end_ns]
pre = [p for t, p in S if t < base[eps[0]] - 0.3e9][-80:]
jobs = collections.Counter(r["node"] for r in recs if r["last"])
miss = collections.Counter(r["node"] for r in recs if r["miss"])
lat = {}
cr = [r for r in recs if r["m"] == "C"]
if cr:
    a = min(r["s"] for r in cr if r["node"] == "asr")
    lat = {"asr_end_ms": round((max(r["e"] for r in cr if r["node"] == "asr") - a) * 1e3, 1),
           "parser_end_ms": round((max(r["e"] for r in cr if r["node"] in ("q", "qh")) - a) * 1e3, 1),
           "goal_ms": round((max(r["e"] for r in cr if r["node"] == "gnd") - a) * 1e3, 1)}
out = {"tag": TAG, "arm": ARM, "idle_W": idle, "window_W": float(pw[2]), "above_idle_W": float(pw[3]),
       "ts_window_above_idle_W": round(sum(win) / len(win) - idle, 3) if win else None,
       "ts_pre_W": round(sum(pre) / len(pre), 3) if pre else None,
       "fan_rpm": sorted(set(f for f in fan if f >= 0)), "phases": phases, "jobs": dict(jobs), "misses": dict(miss),
       "max_late_ms": round(max([r["late_ms"] for r in recs if r["miss"]] or [0.0]), 2), "command": lat,
       "shed": len(re.findall(r"shed=[1-9]", log)), "errors": re.findall(r".*(?:rror|WATCHDOG).*", log)[:5]}
json.dump(out, open(f"{RUN}/{TAG}_metrics.json", "w"), indent=1)
print(json.dumps({k: v for k, v in out.items() if k != "phases"}))
for ph in phases:
    print(f"  {ph['mode']} {ph['t0']:.2f}-{ph['t1']:.2f} s  P {ph['P_meas_W']} W (n {ph['n']})  misses {ph['misses']}")
