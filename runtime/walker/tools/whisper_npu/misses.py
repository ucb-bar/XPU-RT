#!/usr/bin/env python3
"""whisper-npu: deadline misses / sheds / event failures per node and table of one walker mode run, and the command chain
times (ASR = asr + wenc records, parser q / qh, grounding gnd) relative to the command table's epoch base.
A job misses when it was not shed (status 2 / 1) and its last group ended after epoch base + the entry's deadline; counted
for stu, mpc, vad, map, vipl, sup (as vq-rt-gantt-hs / loco-compound).  misses.py RUN ARM T1.table,T2.table,... [CMD_TABLE_INDEX]
-> prints JSON (and RUN/ARM_misses.json)"""
import collections, csv, json, os, re, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import xw_table as xt  # noqa: E402

RUN, ARM, TL = sys.argv[1:4]
CI = int(sys.argv[4]) if len(sys.argv) > 4 else None
TABS = [xt.read_table(t) for t in TL.split(",")]
log = open(f"{RUN}/{ARM}.log").read()
base = {int(m[1]): int(m[3]) for m in re.finditer(r"MODEEP (\d+) mode=(\d+) base_ns=(\d+)", log)}
DLN = {"stu", "mpc", "vad", "map", "vipl", "sup"}
miss, shed, njobs, late = collections.Counter(), collections.Counter(), collections.Counter(), []
cmd = {}
for ti, T in enumerate(TABS):
    p = f"{RUN}/{ARM}.{ti}.csv"
    if not os.path.exists(p):
        continue
    E = {e["id"]: e for e in T["ents"]}
    last = {}
    for e in T["ents"]:
        k = (e["node"], e["inst"]); last[k] = max(last.get(k, -1), e["group"])
    jobs = collections.defaultdict(list)
    for r in csv.DictReader(open(p)):
        e = E[int(r["entry"])]
        jobs[(int(r["epoch"]), e["node"], e["inst"])].append((e, r))
    for (g, nd, inst), rs in jobs.items():
        nm = T["nodes"][nd]["name"]
        b = base.get(g, int(rs[0][1]["t0_ns"]) + int(g * T["hyper_ms"] * 1e6))
        st = [int(r["status"]) for _, r in rs]
        if 2 in st or 1 in st:
            shed[(ti, nm)] += 1
        if ti == CI and nm in ("asr", "wenc", "q", "qh", "gnd"):
            for e, r in rs:
                if int(r["status"]) == 0:
                    s, en = (int(r["start_ns"]) - b) / 1e6, (int(r["end_ns"]) - b) / 1e6
                    c = cmd.setdefault(nm, [1e18, 0.0]); c[0] = min(c[0], s); c[1] = max(c[1], en)
        if nm not in DLN:
            continue
        L = [(e, r) for e, r in rs if e["group"] == last[(nd, inst)]]
        if not L:
            continue
        e, r = L[0]
        njobs[(ti, nm)] += 1
        if int(r["status"]) == 0 and 2 not in st and int(r["end_ns"]) > b + e["dl"] * 1e6 + 1e3:
            miss[(ti, nm)] += 1; late.append((ti, nm, g, round((int(r["end_ns"]) - b) / 1e6 - e["dl"], 2)))
out = {"jobs": {f"{t}:{n}": v for (t, n), v in sorted(njobs.items())}, "misses": {f"{t}:{n}": v for (t, n), v in sorted(miss.items())},
       "shed_jobs": {f"{t}:{n}": v for (t, n), v in sorted(shed.items())}, "late": late[:20],
       "command_ms": {k: [round(v[0], 1), round(v[1], 1)] for k, v in cmd.items()},
       "EVENTFAIL": re.findall(r"^EVENTFAIL .*$", log, re.M), "ASRNPU": re.findall(r"^ASRNPU .*$", log, re.M)}
if "gnd" in cmd:
    out["command_latency_ms"] = round(cmd["gnd"][1], 1)
json.dump(out, open(f"{RUN}/{ARM}_misses.json", "w"), indent=1)
print(json.dumps(out, indent=1))
