#!/usr/bin/env python3
"""Drive legbench.py jobs on the K3 in locked holds (garden queue flock + board /root/dima_k3.lock via guard.sh idle
gate, <= 290 s per hold, a job starts only if the hold has run < BUDGET s; sleep as long as the hold afterwards).
  leg_drive.py jobs.txt res.jsonl      jobs: "<net> <variant> <rt> <acc|time>" """
import json, os, subprocess, sys, time
jobs = [tuple(l.split()) for l in open(sys.argv[1]) if l.strip()]; res = sys.argv[2]
H = "root@10.0.3.2"; RD = "/root/dima_vsros_a7/legged"; SSH = ["ssh", "-o", "BatchMode=yes", "-o", "ServerAliveInterval=15"]
BUD = int(os.environ.get("BUDGET", 120))
def done():
    return {(r["net"], r["variant"], r["rt"], r["mode"]) for r in map(json.loads, open(res))} if os.path.exists(res) else set()
tries = {}
while True:
    todo = [j for j in jobs if j not in done() and tries.get(j, 0) < 2]
    if not todo: break
    sh = ["#!/bin/bash", f"cd {RD}", "rm -f hold.jsonl", "T0=$(date +%s)", "ps -eo pid,user,pcpu,comm --sort=-pcpu | sed -n 2,6p > hold.ps_pre"]
    sh.append("rm -f started.txt")
    for j in todo:
        sh.append(f"[ $(( $(date +%s) - T0 )) -lt {BUD} ] && {{ echo '{' '.join(j)}' >> started.txt; timeout 250 python3 legbench.py {' '.join(j)} --dir {RD} --out hold.jsonl > /dev/null 2>> hold.err; }}")
    sh.append("ps -eo pid,user,pcpu,comm --sort=-pcpu | sed -n 2,6p > hold.ps_post")
    open("/tmp/claude-1172/leghold.sh", "w").write("\n".join(sh) + "\n")
    subprocess.run(["scp", "-q", "/tmp/claude-1172/leghold.sh", f"{H}:{RD}/hold.sh"], check=True)
    t0 = time.time()
    p = subprocess.run(["flock", "/scratch2/dima/mb_k3_ports/.board_queue"] + SSH + [H,
        f"IDLE_MAX_WAIT_S=30 K3RT_ENVLOG=/root/dima_vsros_a7/logs/env.log timeout 295 /root/dima_k3_vsros/guard.sh bash {RD}/hold.sh"],
        capture_output=True, text=True)
    hold = time.time() - t0
    if p.returncode not in (0, 1):
        print("hold refused/failed", p.returncode, p.stderr[-200:], flush=True)
        for j in todo: tries[j] -= 1
        time.sleep(60); continue
    txt = subprocess.run(SSH + [H, f"cat {RD}/hold.jsonl 2>/dev/null; echo ===; cat {RD}/hold.ps_pre {RD}/hold.ps_post; echo ===; cat {RD}/started.txt"], capture_output=True, text=True).stdout
    js, ps, stx = txt.split("===", 2)
    for l in stx.splitlines():
        if l.strip(): j = tuple(l.split()); tries[j] = tries.get(j, 0) + 1
    rs = [json.loads(l) for l in js.splitlines() if l.strip()]
    bad = [l for l in ps.splitlines() if len(l.split()) >= 4 and float(l.split()[2]) > 20 and l.split()[3] not in ("python3", "ps", "bash", "sshd-session", "sed")]
    if bad:
        print("overlap", bad, "discarding", len(rs), flush=True)
    else:
        with open(res, "a") as f:
            for r in rs: f.write(json.dumps(r) + "\n")
        for r in rs: print(f"  {r['net']:5s} {r['variant']:7s} {r['rt']:4s} {r['mode']:4s} {r['status'][:70]} {r.get('median_ms', '')}", flush=True)
    print(f"hold {hold:.0f}s {len(rs)} jobs", flush=True)
    time.sleep(max(hold, 10))
with open(res, "a") as f:
    for j in jobs:
        if j not in done():
            f.write(json.dumps(dict(net=j[0], variant=j[1], rt=j[2], mode=j[3], status="FAILED no result after 2 attempts (abort or timeout; board hold.err)")) + "\n")
print("leg bench done", flush=True)
