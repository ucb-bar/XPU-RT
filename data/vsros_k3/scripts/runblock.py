#!/usr/bin/env python3
"""Run a plan of arms on the K3, one block (one rep of every arm) per hold of /root/dima_k3.lock.

  runblock.py --plan plan.json --reps 5 [--first-rep 1] [--only a,b] [--max-hold-s 280]

Etiquette (PREDECLARE.md): one waiter at a time (this process is the only one that calls flock, and it runs blocks
strictly one after another); a block that would exceed --max-hold-s is split into several holds; after a hold the
script sleeps for the length of that hold before asking for the lock again; guard.sh gives up after 20 s if the
board is not idle (exit 75) instead of holding the lock while it waits, and that run is retried in a later hold.
A run whose post-run /proc/stat shows another user's load (a CPU outside the run's own set busier than 15 %) is
marked `overlap`, kept, and repeated once in a later hold (suffix _retry in the rep id is not used: the retry gets
the next free rep number and the overlapped rep is excluded by analyze via r<i>.overlap).

plan.json: {"point": "<tag>", "arms": [{"name": .., "bin": <elf>, "env": ["K=V"], "cfg": <file>, "chrt": 0,
            "cmd": "<full remote command instead of ./bin>", "rdir": "<existing remote dir to run in>", "est_s": 14}]}
Results: /scratch2/dima/k3_ros2/results/<point>/<arm>/r<i>.*
"""
import argparse, json, os, shlex, subprocess, sys, time
HOST = "root@10.0.3.2"; RROOT = "/root/dima_k3_vsros"; LROOT = os.environ.get("XF_RESULTS", "/scratch2/dima/vsros_sweep/k3/results")
RRUN = os.environ.get("XF_RRUN", "run")   # remote run subdir (round 2: run2)
CM = ["-o", "ControlMaster=auto", "-o", "ControlPath=/tmp/k3vsros_cm_%r@%h:%p", "-o", "ControlPersist=600"]   # one shared connection
SSH = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=60", "-o", "ServerAliveInterval=15"] + CM

def sh(cmd, timeout=None):
    for _ in range(4):
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        if p.returncode != 255: break
        time.sleep(5)
    if p.returncode != 0: print("FAILED:", " ".join(cmd)[:200], p.stderr[-300:], file=sys.stderr)
    return p

def overlap(ldir, r, own_cpus_busy_ok=True):
    """Other users' load during the run: a CPU that the run itself did not use (per its trace-free heuristic:
    utilisation below 2 % would be idle) cannot be told apart from ours by /proc/stat alone, so the check uses
    the ps snapshots: any process outside /root/dima_k3_ros2 above 20 % CPU before or after the run."""
    bad = []
    for tag in ("ps_pre", "ps_post"):
        f = f"{ldir}/r{r}.{tag}"
        if not os.path.exists(f): continue
        for l in open(f).read().splitlines()[1:]:
            x = l.split()
            if len(x) >= 6 and float(x[3]) > 20.0 and x[5] not in ("bin", "ps", "ros_k3_nets", "ros2_bin", "ros2_fam", "run_ros2.sh", "wd.sh", "setsid", "sleep", "k3_rt_run.sh", "prlimit", "meas.sh", "guard.sh", "sshd-session", "sshd", "scp", "sftp-server", "timeout", "taskset", "chrt", "bash"):
                bad.append(f"{tag}:{x[5]}:{x[3]}%")
    return bad

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", required=True); ap.add_argument("--reps", type=int, default=1)
    ap.add_argument("--first-rep", type=int, default=1); ap.add_argument("--only"); ap.add_argument("--timeout", type=float, default=1500)
    ap.add_argument("--no-deploy", action="store_true"); ap.add_argument("--max-hold-s", type=float, default=280.0)
    ap.add_argument("--no-cooldown", action="store_true")
    a = ap.parse_args()
    plan = json.load(open(a.plan)); point = plan["point"]
    arms = [x for x in plan["arms"] if not a.only or x["name"] in a.only.split(",")]
    for arm in arms:
        rdir = arm.get("rdir") or f"{RROOT}/{RRUN}/{point}/{arm['name']}"; ldir = f"{LROOT}/{point}/{arm['name']}"
        arm["_rdir"] = rdir; arm["_ldir"] = ldir
        os.makedirs(ldir, exist_ok=True)
        if a.no_deploy: continue
        sh(SSH + [HOST, f"mkdir -p {rdir}"])
        if arm.get("bin"): sh(["scp", "-q"] + CM + [ arm["bin"], f"{HOST}:{rdir}/bin"])
        for x in ([arm["cfg"]] if arm.get("cfg") else []) + arm.get("extra", []):
            sh(["scp", "-q"] + CM + [ x, f"{HOST}:{rdir}/{os.path.basename(x)}"]); subprocess.run(["cp", x, ldir])
    bad = 0
    todo = [(r, arm) for r in range(a.first_rep, a.first_rep + a.reps) for arm in (arms if r % 2 else arms[::-1])]
    retried = set(); next_rep = a.first_rep + a.reps; hold_no = 0
    while todo:
        grp, est = [], 0.0
        while todo and (not grp or est + todo[0][1].get("est_s", 14) <= a.max_hold_s):
            grp.append(todo.pop(0)); est += grp[-1][1].get("est_s", 14)
        lines = ["#!/bin/bash", "export K3RT_LOCKED=1", "ulimit -n 8192"]
        for r, arm in grp:
            rdir = arm["_rdir"]
            env = [f"K3RT_TRACE_OUT={rdir}/r{r}.trace.bin", f"XPURT_TRACE_OUT={rdir}/r{r}.trace.bin", f"K3RT_RUN_PREFIX={rdir}/r{r}",
                   f"K3RT_ENVLOG={RROOT}/logs/env.log"] + arm.get("env", [])
            if arm.get("cfg"): env.append(f"K3RT_ARM_CFG={rdir}/{os.path.basename(arm['cfg'])}")
            chrt = f"chrt -f {arm['chrt']} " if arm.get("chrt") else ""
            run = arm.get("cmd") or f"taskset -c 0-7 {chrt}./bin"
            run = f"timeout -k 5 {arm.get('limit_s', 60)} {run}"
            lines.append(f"cd {rdir} && chmod +x bin 2>/dev/null; rm -f r{r}.*; " + " ".join(shlex.quote(e) for e in env) +
                         f" {RROOT}/guard.sh {RROOT}/meas.sh {rdir}/r{r} {run}; echo \"{arm['name']} r{r} rc=$?\"")
        hold_no += 1
        script = f"{LROOT}/{point}/hold_{a.first_rep}_{hold_no}.sh"
        open(script, "w").write("\n".join(lines) + "\n")
        sh(SSH + [HOST, f"mkdir -p {RROOT}/{RRUN}/{point} {RROOT}/logs"])
        rs = f"{RROOT}/{RRUN}/{point}/{os.path.basename(script)}"
        sh(["scp", "-q"] + CM + [ script, f"{HOST}:{rs}"])
        t_req = time.time()
        p = subprocess.run(["flock", "/scratch2/dima/mb_k3_ports/.board_queue"] + SSH + [HOST, f"chmod +x {rs}; flock /root/dima_k3.lock bash -c 'date +%s.%N; {rs}; date +%s.%N'"],
                           capture_output=True, text=True, timeout=a.timeout)
        out = p.stdout.strip().split("\n")
        try: hold = float(out[-1]) - float(out[0])
        except Exception: hold = time.time() - t_req
        print(f"[{point}] hold {hold_no}: {len(grp)} runs, held {hold:.0f}s (waited {time.time()-t_req-hold:.0f}s): " + " | ".join(out[1:-1]) + " " + p.stderr.strip()[-200:], flush=True)
        for r, arm in grp:
            rdir, ldir = arm["_rdir"], arm["_ldir"]
            subprocess.run(["scp", "-q"] + CM + [ f"{HOST}:{rdir}/r{r}.*", ldir], capture_output=True)
            if os.path.exists(f"{ldir}/r{r}.trace.bin"):
                sh(SSH + [HOST, f"rm -f {rdir}/r{r}.trace.bin {rdir}/r{r}.part*.bin"])
            rc = open(f"{ldir}/r{r}.rc").read().strip() if os.path.exists(f"{ldir}/r{r}.rc") else "missing"
            ov = overlap(ldir, r)
            redo = None
            if rc == "missing":            # guard refused (board busy) or ssh drop: infrastructure, retry once
                redo = "not run (board busy or infrastructure)"
            elif ov:
                open(f"{ldir}/r{r}.overlap", "w").write(" ".join(ov) + "\n"); redo = "overlap " + " ".join(ov)
            elif rc != "0":
                bad += 1; print(f"  {arm['name']} r{r}: rc={rc}", flush=True)
            if redo:
                print(f"  {arm['name']} r{r}: {redo}", flush=True)
                if (arm["name"], r) not in retried and len(retried) < 3 * len(arms):
                    nr = next_rep; next_rep += 1
                    retried.add((arm["name"], nr)); todo.append((nr, arm))
                    print(f"  -> repeated as r{nr}", flush=True)
                else: bad += 1
        if todo and not a.no_cooldown:
            time.sleep(max(hold, 5.0))
    sys.exit(1 if bad else 0)

if __name__ == "__main__":
    main()
