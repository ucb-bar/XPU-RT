#!/usr/bin/env python3
"""Drive a17run.py jobs on the K3 in locked holds (garden queue + board lock via guard.sh idle gate, <= 290 s, a job
starts only while the hold has run < BUDGET s); outputs fetched to a17/vout after each hold and deleted on the board.
  a17_drive.py jobs.txt done.txt     jobs: "<name> <onnx path on board> <cpu|ep> <input path on board>" """
import os, subprocess, sys, time
jobs = [l.split() for l in open(sys.argv[1]) if l.strip()]; donef = sys.argv[2]
H = "root@10.0.3.2"; RD = "/root/dima_vsros_a7/a17"; L = "/scratch2/dima/vsros_sweep/a7_riscv/a17/vout"; os.makedirs(L, exist_ok=True)
SSH = ["ssh", "-o", "BatchMode=yes", "-o", "ServerAliveInterval=15"]; BUD = int(os.environ.get("BUDGET", 150))
done = lambda: set(open(donef).read().split()) if os.path.exists(donef) else set()
tries = {}
while True:
    todo = [j for j in jobs if j[0] not in done() and tries.get(j[0], 0) < 2]
    if not todo: break
    sh = ["#!/bin/bash", f"cd {RD}", "T0=$(date +%s)", "rm -f started.txt hold.log"]
    for n, o, rt, inp in todo:
        sh.append(f"[ $(( $(date +%s) - T0 )) -lt {BUD} ] && {{ echo {n} >> started.txt; timeout 240 python3 a17run.py {o} {rt} {inp} out/{n}.npy >> hold.log 2>&1 || echo FAIL {n} >> hold.log; }}")
    open("/tmp/claude-1172/a17hold.sh", "w").write("\n".join(sh) + "\n")
    subprocess.run(["scp", "-q", "/tmp/claude-1172/a17hold.sh", f"{H}:{RD}/hold.sh"], check=True)
    t0 = time.time()
    p = subprocess.run(["flock", "/scratch2/dima/mb_k3_ports/.board_queue"] + SSH + [H,
        f"IDLE_MAX_WAIT_S=60 K3RT_ENVLOG=/root/dima_vsros_a7/logs/env.log timeout 295 /root/dima_k3_vsros/guard.sh bash {RD}/hold.sh"], capture_output=True, text=True)
    hold = time.time() - t0
    st = subprocess.run(SSH + [H, f"cat {RD}/started.txt {RD}/hold.log 2>/dev/null"], capture_output=True, text=True).stdout
    started = [l for l in st.splitlines() if l and not l.startswith(("A17RUN", "FAIL", "[", " ")) and " " not in l]
    for n in started: tries[n] = tries.get(n, 0) + 1
    subprocess.run(["scp", "-q", f"{H}:{RD}/out/*.npy", L], capture_output=True)
    subprocess.run(SSH + [H, f"rm -f {RD}/out/*.npy"])
    ok = [l.split()[1] for l in st.splitlines() if l.startswith("A17RUN")]
    with open(donef, "a") as f:
        for n in started:
            if os.path.exists(f"{L}/{n}.npy") and not any(l == f"FAIL {n}" for l in st.splitlines()): f.write(n + "\n")
            elif any(l == f"FAIL {n}" for l in st.splitlines()): f.write(n + "\n"); open(f"{L}/{n}.FAILED", "w").write(st)
    print(f"hold {hold:.0f}s rc={p.returncode} started={len(started)}", "|".join(l[:100] for l in st.splitlines() if l.startswith(("A17RUN", "FAIL"))), flush=True)
    time.sleep(max(hold, 10))
print("a17 drive done", flush=True)
