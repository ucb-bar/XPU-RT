#!/usr/bin/env python3
"""Host test of deferral (vq-rt-gantt-hs, DESIGN.md "Deferral") on the walker core with the synth executor.

The vq-rt-gantt-hs command table on the VENTUNO Q: the parser's first call waits on the ASR (another walker's list), and
both are planned with the ASR's expected time. When the ASR runs late (board run r1_pro: 778 ms vs 529 ms planned), the
parser entry holds the fixed-order NPU list and the protected student behind it misses its windows (11 shed as stale).
Here: hart 0 = the NPU list (student every 10 ms, 0.2 ms; a 3-entry parser chain planned right after the ASR), hart 1 =
the ASR (planned 5 ms, real 25 ms). Without --defer the students behind the chain go stale; with --defer 1 the chain is
set aside, runs once the ASR is done in the gaps before the student gates, and every student runs on time.
  python3 tests/host/test_defer.py BUILD/xwsynth_host WORKDIR"""
import csv, os, re, subprocess, sys
BIN, W = sys.argv[1], sys.argv[2]
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "tools"))
import xw_table as xt  # noqa: E402

os.makedirs(W, exist_ok=True)
fails = []
US = {"stu": (1, 200), "asr": (1, 25000), "q": (1, 2000)}
open(f"{W}/models.txt", "w").write("".join(f"model {n} spin 0 0 {u} {us}\n" for n, (u, us) in US.items()))
H = 40.0
E = []
for k in range(4):                              # students at 0, 10, 20, 30 on hart 0
    E.append(xt.Entry(id=len(E), node="stu", inst=k, group=0, job=len(E), u0=0, u1=1, start=10.0 * k, dur=0.2, rem=0.2,
                      rel=10.0 * k, dl=10.0 * k + 10.0, root=True, cpus=[0], preds=[(len(E) - 1, 0)] if k else []))
asr = len(E)
E.append(xt.Entry(id=asr, node="asr", inst=0, group=0, job=asr, u0=0, u1=1, start=0.0, dur=5.0, rem=5.0, rel=0.0, dl=H,
                  root=True, cpus=[1], preds=[(asr, 1)]))
prev = asr
for c in range(3):                              # parser chain planned at 5, 7, 9 ms (after the planned ASR)
    i = len(E)
    E.append(xt.Entry(id=i, node="q", inst=c, group=0, job=i, u0=0, u1=1, start=5.0 + 2.0 * c, dur=2.0, rem=2.0, rel=0.0,
                      dl=H + 100.0, root=False, cpus=[0], preds=[(prev, 0)]))
    prev = i
E[0].preds.append((3, 1)); E[asr + 1].preds.append((prev, 1))
nodes = [("stu", "stu", 10.0, 10.0), ("asr", "asr", H, H), ("q", "q", H, H + 100.0)]
xt.write_table(f"{W}/defer.txt", H, 12, 2, 0.0, nodes, len(E), E, comment="test_defer: ASR 5x late, parser chain behind it")
T = xt.read_table(f"{W}/defer.txt")


def run(*flags):
    p = subprocess.run([BIN, f"{W}/models.txt", f"{W}/defer.txt", f"{W}/out", "--platform", "flat", "--shed", "1",
                        "--shed-class", "stu:0,asr:3,q:3", *flags], capture_output=True, text=True, timeout=300)
    if p.returncode:
        fails.append(f"rc {p.returncode} {flags}: {p.stderr[-300:]}")
    rows = list(csv.DictReader(open(f"{W}/out.0.csv")))
    t0 = int(rows[0]["t0_ns"])
    st = {"stu_shed": 0, "stu_late": 0, "q_run": 0, "q_shed": 0, "q_end_ms": 0.0}
    for r in rows:
        ep = int(r["epoch"])
        if ep < T["warm"]:
            continue
        e = T["ents"][int(r["entry"])]
        n = T["nodes"][e["node"]]["name"]
        end = (int(r["end_ns"]) - t0) / 1e6 - ep * H
        if n == "stu":
            st["stu_shed"] += r["status"] == "2"
            st["stu_late"] += r["status"] == "0" and end > e["dl"] + 0.5
        if n == "q":
            st["q_run"] += r["status"] == "0"
            st["q_shed"] += r["status"] == "2"
            if r["status"] == "0":
                st["q_end_ms"] = max(st["q_end_ms"], round(end, 1))
    return p.stdout, st


o0, s0 = run()
o1, s1 = run("--defer", "1")
nd = sum(int(m[1]) for m in re.finditer(r"^DEFER table=\S+ deferred_entries=(\d+)", o1, re.M))
if not (s0["stu_shed"] + s0["stu_late"]):
    fails.append(f"no student harmed without deferral (ASR not late enough on this host?): {s0}")
if s1["stu_shed"] or s1["stu_late"]:
    fails.append(f"students shed / late with --defer 1: {s1}")
if s1["q_run"] < 3 * (T["epochs"] - T["warm"]) - 3 or s1["q_shed"] > 3:
    fails.append(f"parser chain not run in full with --defer 1: {s1}")
if not nd:
    fails.append("no DEFER count")
if "DEFER " in o0:
    fails.append("DEFER lines without --defer")
# overrun: the ASR 37 ms of a 40 ms epoch, so the chain cannot end inside the epoch: it is shed, the students stay safe
open(f"{W}/models.txt", "w").write("".join(f"model {n} spin 0 0 {u} {us}\n" for n, (u, us) in {**US, "asr": (1, 37000)}.items()))
o2, s2 = run("--defer", "1")
if s2["stu_shed"] or s2["stu_late"]:
    fails.append(f"students shed / late when the deferred chain overruns the epoch: {s2}")
if not s2["q_shed"]:
    fails.append(f"overrunning deferred chain not shed: {s2}")
print(f"defer: without {s0}; with --defer 1 {s1}, deferred entries {nd}; chain overrunning the epoch {s2}")
print("FAILS:", ", ".join(fails) if fails else "none")
sys.exit(1 if fails else 0)
