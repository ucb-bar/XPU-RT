#!/usr/bin/env python3
"""k3_mmrt copy of k3_stacks/scripts/mkruns.py (reference arms c1 and emu=fixed, 30 s, any spec / schedule).

Original docstring: Multi-model smoke runs on the K3: one harness_k3ir process per (node, core set), all on one CLOCK_REALTIME epoch.

  mkruns.py STACK ARM RUN      -> board/up/rounds/s_<STACK>_<ARM>_<RUN>.sh and work/runs/s_<STACK>_<ARM>_<RUN>.json

ARM fixed: the XPU-RT schedule (work/sched/scheduled_stack_<STACK>_auto_profiled.json, node granularity) as a
           static table: each (node, core set) group of instances is a process released at its table start
           offsets in a 1000 ms hyperperiod (time-triggered; a late job starts right after the previous one).
ARM c1:    the hand partition (results/load.json, mkspecs.c1_partition): one process per node on its disjoint
           core block, released every period (FIFO, nothing skipped).
Both arms: SCHED_OTHER with rate-ordered nice values (loco -15, viplanner -10, perception -5, smolvla 0); SCHED_FIFO
hangs the runtime (k3ir pool threads spin-wait without yielding, a FIFO spinner starves a same-core thread). Idle pool
workers: see SPIN. 10 s.
"""
import json
import re
import sys
from collections import defaultdict

S = "/scratch2/dima/k3_stacks"
M = "/scratch2/dima/k3_mmkopt"
NODE = {  # model dir, build, flags (best single-cluster flags of the profiles)
    "loco": ("dlm", "int8", "--pool 1 --fuse-rowq --attn 1"),
    "viplanner": ("vipl", "mixed_nhwc", "--pool 1"),
    "clipseg": ("clip", "mixed", "--pool 1 --attn 6"),
    "da2_depth": ("da2", "mixed", "--pool 1 --attn 6"),
    "da2_depth_2hz": ("da2", "mixed", "--pool 1 --attn 6"),
    "smolvla": ("svla", "mixall", "--pool 1 --attn 7"),
}
PRIO = {"loco": -15, "viplanner": -10, "clipseg": -5, "da2_depth": -5, "da2_depth_2hz": -5, "smolvla": 0}
H = 1000.0
# idle-worker spin before sleeping: c1 keeps the runtime default (2^22; disjoint cores); the static table time-shares
# cores between processes, so its idle workers must sleep soon (2^14). Alone, 2^12 costs the student 14.6 -> 17.0 ms.
SPIN = {"c1": 22, "fixed": 14}
DUR = 30
LEAD_S = 15


def cpus_of(hw):
    out = []
    for m in hw.split("+"):
        k, i = re.match(r"CPU_([PE])#(\d+)", m).groups()
        out.append(int(i) + (0 if k == "P" else 8))
    return out


def cmd(node, cpus, period, hyper, offsets, deadline, tag, spin):
    m, b, fl = NODE[node]
    be = "x100" if cpus[0] < 8 else "a100"
    cs = f"{cpus[0]}-{cpus[-1]}" if len(cpus) > 1 else f"{cpus[0]}"
    if m == "dlm":
        base = (f"./k3ir_stacks ddpm dlm/{b}/pk.plan dlm/{b}/pk.wblob dlm/{b}/pk.cblob --win dlm/win_5.bin "
                f"--sched dlm/sched_5.bin --temb dlm/temb.bin")
    elif m == "svla":
        d = f"svla/{b}"
        base = (f"./k3ir_stacks chunk {d}/vision.plan {d}/vision.wblob {d}/vision.cblob {d}/prefix.plan {d}/prefix.wblob "
                f"{d}/prefix.cblob {d}/step.plan {d}/step.wblob {d}/step.cblob --obs svla/obs_L6.bin "
                f"--temb svla/temb.bin --steps 5 --nobs 1")
    else:
        base = f"./k3ir_stacks run {m}/{b}/pk.plan {m}/{b}/pk.wblob {m}/{b}/pk.cblob --in {m}/in1.bin --iters 1"
    offs = ",".join(f"{o:.3f}" for o in offsets)
    return (f"timeout 75 nice -n {PRIO[node]} {base} --cpus {cs} --backend {be} {fl} --spin-log2 {spin} --name {tag} "
            f"--period-ms {period:.3f} --hyper-ms {hyper:.3f} --offsets-ms {offs} --deadline-ms {deadline:.3f} "
            f"--epoch-ns $E --duration-s {DUR} --warm 2 --trace $O/{tag}.csv > $O/{tag}.log 2>&1 &")


def main():
    stack, arm, run = sys.argv[1], sys.argv[2], sys.argv[3]
    specp = sys.argv[4] if len(sys.argv) > 4 else f"{S}/results/specs/stack_{stack}.json"
    schedp = sys.argv[5] if len(sys.argv) > 5 else f"{S}/work/sched/scheduled_stack_{stack}_auto_profiled.json"
    tagrate = sys.argv[6] if len(sys.argv) > 6 else "d"
    spec = json.load(open(specp))
    nets = spec["networks"]
    procs = []
    if arm == "fixed":
        sch = json.load(open(schedp))
        g = defaultdict(list)
        for v in sch["dispatches"].values():
            n, k = re.match(r"(.*?)(\d+)$", v["job_name"]).groups()
            g[(n, v["hardware_target"])].append((int(k), float(v["start_time"])))
        for i, ((n, hw), L) in enumerate(sorted(g.items())):
            L.sort(key=lambda x: x[1])
            procs.append({"node": n, "cpus": cpus_of(hw), "tag": f"{n}_{i}", "period": nets[n]["period"],
                          "hyper": H, "offsets": [s for _, s in L], "inst": [k for k, _ in L]})
    else:
        part = json.load(open(f"{S}/results/load.json"))[stack.rstrip("r")]["c1_partition"]
        if not part:
            raise SystemExit(f"stack {stack}: no hand partition (does not fit)")
        for n, (k, cpus) in part.items():
            T = nets[n]["period"]
            procs.append({"node": n, "cpus": cpus, "tag": n, "period": T, "hyper": T, "offsets": [0.0], "inst": [0]})
    name = f"r_{stack}{tagrate}_{arm}_{run}"
    lines = ["#!/bin/bash", f"# {name}: {len(procs)} processes, {DUR} s, generated by scripts/mkruns.py",
             "cd /root/dima_k3_mmkopt", f"O=out/{name}; rm -rf $O; mkdir -p $O",
             f"E=$(( $(date +%s%N) + {LEAD_S} * 1000000000 ))", "echo $E > $O/epoch"]
    for p in procs:
        deadline = nets[p["node"]]["window_duration"]
        # a table offset is the start time, not the release: the job's deadline is checked offline against its
        # nominal release (instance k at k * period); the driver's own miss count uses deadline + offset slack
        lines.append(cmd(p["node"], p["cpus"], p["period"], p["hyper"], p["offsets"], deadline, p["tag"], SPIN[arm]))
    lines += ["while [ $(date +%s%N) -lt $E ]; do sleep 0.05; done", "grep '^cpu[0-9]' /proc/stat > $O/stat0",
              f"sleep {DUR}", "grep '^cpu[0-9]' /proc/stat > $O/stat1", "wait",
              "grep -h '^RESULT' $O/*.log | sed \"s/^/" + name + " /\"",
              "grep -h -E 'k3ir|rror|warm-up' $O/*.log | head -5"]
    open(f"{M}/board/up/rounds/{name}.sh", "w").write("\n".join(lines) + "\n")
    import os
    os.makedirs(f"{M}/work/runs", exist_ok=True)
    json.dump({"stack": stack, "arm": arm, "run": run, "spec": specp, "sched": schedp, "procs": procs,
               "deadline": {n: nets[n]["window_duration"] for n in nets},
               "period": {n: nets[n]["period"] for n in nets}, "edges": spec["edges"], "duration_s": DUR},
              open(f"{M}/work/runs/{name}.json", "w"), indent=1)
    print(name, len(procs), "processes")


if __name__ == "__main__":
    main()
