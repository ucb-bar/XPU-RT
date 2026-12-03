#!/usr/bin/env python3
"""Host test of event work (DESIGN.md "Events") on the walker core with the synth executor, in a mode run.

Tables (40 ms): E = the student every 10 ms (0.2 ms, protected) on hart 0; C = E plus a command: the ASR on hart 1 (planned
5 ms) and a 3-call parser chain on hart 0 planned right after it (2 ms each), both event work. Sequence E x2, C, E x8.
  late:     the ASR takes 37 ms (7x its plan): the chain cannot end inside C; it is carried into the E tables and
            completes there; 0 students shed or late; no event job shed or failed.
  deadline: the ASR takes 80 ms with a 50 ms per-command deadline: the chain fails explicitly (status 4, EVENT
            failed_jobs) instead of being shed; 0 students shed or late; the ASR itself is never shed.
  --defer 0: as `late` without deferral: the waiting chain holds the student list (the failure deferral fixes).
  python3 tests/host/test_events.py BUILD/xwsynth_host WORKDIR"""
import csv, os, re, subprocess, sys
BIN, W = sys.argv[1], sys.argv[2]
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "tools"))
import xw_table as xt  # noqa: E402

os.makedirs(W, exist_ok=True)
fails = []
H = 40.0


def table(path, cmd):
    E = []
    for k in range(4):
        E.append(xt.Entry(id=len(E), node="stu", inst=k, group=0, job=len(E), u0=0, u1=1, start=10.0 * k, dur=0.2, rem=0.2,
                          rel=10.0 * k, dl=10.0 * k + 10.0, root=True, cpus=[0], preds=[(len(E) - 1, 0)] if k else []))
    E[0].preds.append((3, 1))
    nodes = [("stu", "stu", 10.0, 10.0)]
    if cmd:
        a = len(E)
        E.append(xt.Entry(id=a, node="asr", inst=0, group=0, job=a, u0=0, u1=1, start=0.0, dur=5.0, rem=5.0, rel=0.0, dl=H,
                          root=True, cpus=[1], preds=[]))
        prev = a
        for c in range(3):
            i = len(E)
            E.append(xt.Entry(id=i, node="q", inst=c, group=0, job=i, u0=0, u1=1, start=5.0 + 2.0 * c, dur=2.0, rem=2.0,
                              rel=0.0, dl=H, root=False, cpus=[0], preds=[(prev, 0)]))
            prev = i
        nodes += [("asr", "asr", H, H), ("q", "q", H, H)]
    xt.write_table(path, H, 1, 0, 0.0, nodes, len(E), E, comment=f"test_events: {'command' if cmd else 'easy'} table")


table(f"{W}/E.txt", False)
table(f"{W}/C.txt", True)
TE, TC = xt.read_table(f"{W}/E.txt"), xt.read_table(f"{W}/C.txt")
SEQ, NEP = "0:2,1:1,0:8", 11


def run(asr_us, *flags):
    open(f"{W}/models.txt", "w").write(f"model stu spin 0 0 1 200\nmodel asr spin 0 0 1 {asr_us}\nmodel q spin 0 0 1 2000\n")
    for f in os.listdir(W):
        if f.startswith("out."):
            os.remove(f"{W}/{f}")
    p = subprocess.run([BIN, f"{W}/models.txt", f"{W}/E.txt,{W}/C.txt", f"{W}/out", "--platform", "flat", "--shed", "1",
                        "--shed-class", "stu:0,asr:3,q:3", "--event", "asr,q", "--mode-epochs", str(NEP), "--mode-seq", SEQ,
                        *flags], capture_output=True, text=True, timeout=300)
    if p.returncode:
        fails.append(f"rc {p.returncode} {flags}: {p.stderr[-300:]}")
    st = {"stu_shed": 0, "stu_late": 0, "q_run": 0, "q_shed": 0, "q_fail": 0, "asr_run": 0, "asr_shed": 0, "q_last_epoch": -1}
    t0 = None
    for ti, T in ((0, TE), (1, TC)):
        path = f"{W}/out.{ti}.csv"
        if not os.path.exists(path):
            continue
        for r in csv.DictReader(open(path)):
            t0 = int(r["t0_ns"])
            e = T["ents"][int(r["entry"])]
            n = T["nodes"][e["node"]]["name"]
            ep, s = int(r["epoch"]), r["status"]
            end = (int(r["end_ns"]) - t0) / 1e6 - ep * H
            if n == "stu":
                st["stu_shed"] += s == "2"
                st["stu_late"] += s == "0" and end > e["dl"] + 0.5
            elif n == "q":
                st["q_run"] += s == "0"
                st["q_shed"] += s == "2"
                st["q_fail"] += s == "4"
                if s == "0":
                    st["q_last_epoch"] = max(st["q_last_epoch"], int((int(r["end_ns"]) - t0) / 1e6 // H))
            elif n == "asr":
                st["asr_run"] += s == "0"
                st["asr_shed"] += s == "2"
    ev = {m[1]: int(m[2]) for m in re.finditer(r"^EVENT table=\S+ node=(\S+) failed_jobs=(\d+)", p.stdout, re.M)}
    car = sum(int(m[1]) for m in re.finditer(r"^DEFER table=\S+ deferred_entries=\d+ carried_entries=(\d+)", p.stdout, re.M))
    return st, ev, car


late, ev_l, car_l = run(37000, "--defer", "1")
if late["stu_shed"] or late["stu_late"]:
    fails.append(f"late ASR: students shed / late {late}")
if late["q_run"] != 3 or late["q_shed"] or late["q_fail"] or late["asr_shed"] or late["asr_run"] != 1:
    fails.append(f"late ASR: the command did not complete in full {late}")
if late["q_last_epoch"] < 3 or not car_l:
    fails.append(f"late ASR: the chain was not carried into a later table (last epoch {late['q_last_epoch']}, carried {car_l})")
if any(ev_l.values()):
    fails.append(f"late ASR: event failures {ev_l}")
dl, ev_d, _ = run(80000, "--defer", "1", "--event-deadline-ms", "50")
if dl["stu_shed"] or dl["stu_late"]:
    fails.append(f"deadline: students shed / late {dl}")
if dl["q_fail"] != 3 or dl["q_run"] or dl["q_shed"] or ev_d.get("q") != 3 or dl["asr_shed"]:
    fails.append(f"deadline: no explicit failure, or silent loss {dl} {ev_d}")
nodef, _, _ = run(37000, "--defer", "0")
if not (nodef["stu_shed"] + nodef["stu_late"]):
    fails.append(f"--defer 0: no student harmed (ASR not late enough on this host?) {nodef}")
print(f"events: late ASR {late} carried {car_l}; deadline {dl} {ev_d}; --defer 0 {nodef}")
print("FAILS:", ", ".join(fails) if fails else "none")
sys.exit(1 if fails else 0)
