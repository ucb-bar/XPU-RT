#!/usr/bin/env python3
"""Drive a7bench.py jobs on the K3 (or K1) in short locked holds.

  bench_drive.py --jobs jobs.txt --res results/bench_k3.jsonl [--board k3|k1]

jobs.txt: "<model> <variant> <rt>" per line. Jobs already in the result file (status ok or FAILED) are skipped.
K3: garden flock /scratch2/dima/mb_k3_ports/.board_queue + board flock /root/dima_k3.lock via guard.sh (idle gate,
gives up after 20 s); one hold runs jobs until 200 s have elapsed; after a hold, sleep as long as the hold.
ps snapshots before/after each hold; if another process > 20 % CPU is seen, the hold's results are discarded and the
jobs are repeated (at most twice per job).
K1: ssh k1, per-core idle check before each hold (no lock exists there; serial use).
"""
import argparse, json, os, subprocess, sys, time
ap = argparse.ArgumentParser()
ap.add_argument("--jobs", required=True); ap.add_argument("--res", required=True); ap.add_argument("--board", default="k3")
ap.add_argument("--budget", type=float, default=200.0)
a = ap.parse_args()
K3 = a.board == "k3"
HOST = "root@10.0.3.2" if K3 else "k1"
RD = "/root/dima_vsros_a7" if K3 else "/root/dima_vsros_a7_k1"
SSH = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=60", "-o", "ServerAliveInterval=15"]
OK_PROCS = {"python3", "ps", "bash", "sshd", "sshd-session", "timeout", "flock", "guard.sh", "sleep", "awk", "grep", "paste"}


def done_keys():
    d = set()
    if os.path.exists(a.res):
        for l in open(a.res):
            r = json.loads(l); d.add((r["model"], r["variant"], r["rt"]))
    return d


jobs = [tuple(l.split()) for l in open(a.jobs) if l.strip()]
tries = {}
while True:
    todo = [j for j in jobs if j not in done_keys() and tries.get(j, 0) < 3]
    if not todo:
        break
    for j in todo: tries[j] = tries.get(j, 0) + 1
    lines = ["#!/bin/bash", f"cd {RD}", "ps -eo pid,user,psr,pcpu,etime,comm --sort=-pcpu | head -8 > res/hold.ps_pre",
             "rm -f res/hold.jsonl", "T0=$(date +%s)"]
    for m, v, rt in todo:
        lines.append(f"[ $(( $(date +%s) - T0 )) -lt {int(a.budget)} ] && timeout 120 python3 board/a7bench.py {m} {v} {rt} "
                     f"--dir {os.environ.get('ONNXDIR', 'onnx')} --board {a.board} --out res/hold.jsonl > /dev/null 2>> res/hold.err")
    lines.append("ps -eo pid,user,psr,pcpu,etime,comm --sort=-pcpu | head -8 > res/hold.ps_post")
    loc = f"/tmp/claude-1172/a7_hold_{a.board}.sh"
    os.makedirs(os.path.dirname(loc), exist_ok=True)
    open(loc, "w").write("\n".join(lines) + "\n")
    subprocess.run(["scp", "-q", loc, f"{HOST}:{RD}/res/hold.sh"], check=True)
    t0 = time.time()
    if K3:
        cmd = ["flock", "/scratch2/dima/mb_k3_ports/.board_queue"] + SSH + [HOST,
               f"IDLE_MAX_WAIT_S=20 K3RT_ENVLOG={RD}/logs/env.log timeout 290 /root/dima_k3_vsros/guard.sh bash {RD}/res/hold.sh"]
    else:
        cmd = SSH + [HOST, f"bash {RD}/idle_k1.sh && timeout 290 bash {RD}/res/hold.sh"]
    p = subprocess.run(cmd, capture_output=True, text=True)
    hold = time.time() - t0
    if p.returncode != 0:
        print(f"hold refused/failed rc={p.returncode}: {p.stderr.strip()[-300:]}", flush=True)
        for j in todo: tries[j] -= 1
        time.sleep(60); continue
    subprocess.run(["scp", "-q", f"{HOST}:{RD}/res/hold.jsonl", f"{HOST}:{RD}/res/hold.ps_pre", f"{HOST}:{RD}/res/hold.ps_post",
                    "/tmp/claude-1172/"], capture_output=True)
    bad = []
    for tag in ("ps_pre", "ps_post"):
        f = f"/tmp/claude-1172/hold.{tag}"
        if os.path.exists(f):
            for l in open(f).read().splitlines()[1:]:
                x = l.split()
                if len(x) >= 6 and float(x[3]) > 20.0 and x[5] not in OK_PROCS: bad.append(f"{tag}:{x[5]}:{x[3]}")
    rs = [json.loads(l) for l in open("/tmp/claude-1172/hold.jsonl")] if os.path.exists("/tmp/claude-1172/hold.jsonl") else []
    os.remove("/tmp/claude-1172/hold.jsonl") if rs else None
    if bad:
        print(f"hold overlap {bad}: discarding {len(rs)} results", flush=True)
    else:
        with open(a.res, "a") as f:
            for r in rs: f.write(json.dumps(r) + "\n")
        for r in rs:
            print(f"  {r['model']:16s} {r['variant']:7s} {r['rt']:9s} {r['status'][:60]:10s} "
                  f"med={r.get('median_ms', -1):.3f}ms relL2={r.get('rel_l2_mean', -1):.4f}", flush=True)
    print(f"hold {hold:.0f}s, {len(rs)} jobs", flush=True)
    time.sleep(max(hold, 10))
with open(a.res, "a") as f:
    for j in jobs:
        if j not in done_keys():
            f.write(json.dumps(dict(model=j[0], variant=j[1], rt=j[2], board=a.board, ts=time.strftime("%FT%T"),
                                    status="FAILED no result after 3 attempts (process aborted or timed out; see board res/hold.err)")) + "\n")
print("bench done", flush=True)
