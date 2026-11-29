#!/usr/bin/env python3
"""Walker tables for the XPU-RT arm: specs/<fam>_table.json (aperiodic member: period = window = H, one instance,
release 0; hyperperiod_ms = table epoch length E_tab = ceil(latest scheduled end, 50 ms) + 100 ms, so that the
warm-up epoch drains before the measured epoch starts; release offsets within an epoch are the schedule's), then
mm_tools table with epochs 2 (warm 1 + 1 measured)."""
import json, math, subprocess, sys
PRE = sys.argv[1] if len(sys.argv) > 1 else ""   # "cpsat_": Amendment A2 arm
K = "/scratch2/dima/vsros_sweep/k3_synth"
T = f"{K}/modelblaster/harness_k3ir/mm_tools.py"
N = "loco=loco,viplanner=vipl,da2_depth_2hz=da2,clipseg=clip,smolvla=svla"
for fam in ("legged_nav", "legged_vla"):
    S = json.load(open(f"{K}/specs/{fam}.json"))
    D = json.load(open(f"{K}/sched/{PRE}{fam}.json"))["dispatches"]
    end = max(float(v["start_time"]) + float(v["duration"]) for v in D.values())
    H = S["horizon_ms"]
    E = math.ceil(end / 50.0) * 50.0 + 100.0
    for n, v in S["networks"].items():
        if "period" not in v:
            v.update(period=H, window_duration=H, num_instances=1)
    S["hyperperiod_ms"] = E
    Dfull = json.load(open(f"{K}/sched/{PRE}{fam}.json"))
    for v in Dfull["dispatches"].values():   # the aperiodic job is named without an instance number
        if v["job_name"] in S["networks"]:
            v["job_name"] += "0"
    json.dump(Dfull, open(f"{K}/sched/{PRE}{fam}_tabin.json", "w"))
    S["_table_note"] = f"table epoch {E} ms (latest scheduled end {end:.2f} ms + margin); aperiodic period=window=H={H}"
    json.dump(S, open(f"{K}/specs/{PRE}{fam}_table.json", "w"), indent=1)
    subprocess.run([sys.executable, T, "table", f"{K}/sched/{PRE}{fam}_tabin.json", f"{K}/specs/{PRE}{fam}_table.json",
                    f"{K}/work/groups.json", "--nodes", N, "--out", f"{K}/board/up/tabs/x_{PRE}{fam}.txt",
                    "--epochs", "2", "--warm", "1"], check=True)
    print(fam, "latest end", round(end, 2), "epoch", E)
