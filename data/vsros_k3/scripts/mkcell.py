#!/usr/bin/env python3
"""vsros_sweep K3: solve, build and plan one cell (family x config).

  mkcell.py <family> [--cfg full] [--no-build] [--resolve]

1. XPU-RT solve (clean tree, PREDECLARE: --solver auto --time-limit 120 --profiled --core-time-price auto, shard,
   handoff_ms in the spec) -> bins/<cell>/sched.json
2. builds: bin_xpurt (static walker), bin_thr -> libk3rt.a (ROS 2 arm objects)
3. ROS 2 arm config (placement rule: fastest kind at width 1, own core, decreasing cost; overflow -> least-loaded core
   of that kind) -> bins/<cell>/ros_cfg.txt; plan.json for runblock.py
"""
import argparse, csv, glob, json, os, shutil, subprocess, sys
VS = "/scratch2/dima/vsros_sweep/k3"; XP = f"{VS}/xpurt"; GEN = "gen_vs"
RB = "/root/dima_k3_vsros"; W = "/root/dima_k3_watch/k3_rt_run.sh"
ENV = f"source {VS}/env.sh; "


def sh(cmd):
    return subprocess.run(cmd, shell=True, capture_output=True, text=True, executable="/bin/bash")


def w1(m, hw):
    f = sorted(glob.glob(f"{XP}/{GEN}/profile/{hw}/spacemit_k3/{m}/{m}.int8/*/topo_0/results.csv"))
    return sum(float(r["mean_time_ns"]) for r in csv.DictReader(open(f[-1]))) / 1e6


def placement(spec, cfgname):
    p, e = spec["hardware"]["machines"]["cpu_p"], spec["hardware"]["machines"]["cpu_e"]
    cores = {"x100": list(range(p)), "a100": list(range(8, 8 + e))}
    H = spec["horizon_ms"]; nets = spec["networks"]
    cost = {n: {"x100": w1(n, "ime_k3_x100"), "a100": w1(n, "ime_k3_a100")} for n in nets}
    used = {c: 0.0 for k in cores for c in cores[k]}; taken = set(); out = {}
    for n in sorted(nets, key=lambda n: -min(cost[n].values())):
        k = min(("x100", "a100"), key=lambda k: (cost[n][k], k != "x100"))
        u = cost[n][k] * nets[n].get("num_instances", 1) / H
        free = [c for c in cores[k] if c not in taken]
        c = free[0] if free else min(cores[k], key=lambda c: used[c])
        taken.add(c); used[c] += u
        out[n] = dict(kind=k, cpu=c, cost_ms=cost[n][k], other_ms=cost[n]["a100" if k == "x100" else "x100"])
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("family"); ap.add_argument("--cfg", default="full")
    ap.add_argument("--no-build", action="store_true"); ap.add_argument("--resolve", action="store_true")
    a = ap.parse_args()
    cell = f"{a.family}_{a.cfg}"; specf = f"{VS}/specs/{cell}.json"; spec = json.load(open(specf))
    out = f"{VS}/bins/{cell}"; os.makedirs(out, exist_ok=True)
    nets = ",".join(spec["networks"]); H = spec["horizon_ms"]
    sched = f"{out}/sched.json"
    if a.resolve or not os.path.exists(sched):
        name = f"vs_{cell}"; sp = f"{XP}/specs_run/{name}.json"; os.makedirs(os.path.dirname(sp), exist_ok=True)
        shutil.copy(specf, sp)
        res = f"{XP}/schedules/scheduled_{name}_auto_profiled.json"
        if os.path.exists(res): os.remove(res)
        p = sh(ENV + f"cd {XP} && nice -n 10 $PY scripts/run_xpurt_schedule.py --networks-json {sp} --solver auto "
                     f"--time-limit 120 --profiled --core-time-price auto > {out}/solve.log 2>&1")
        if not os.path.exists(res):
            print(f"[{cell}] solve FAILED (see {out}/solve.log)"); sys.exit(1)
        shutil.copy(res, sched)
        for f in glob.glob(f"{XP}/plots/*{name}*"): os.remove(f)
        print(f"[{cell}] solved: " + sh(f"grep -iE 'makespan|solver|status' {out}/solve.log | tail -4").stdout.replace("\n", " | ")[:400])
    # A2: second XPU-RT arm, warm-started CP-SAT (120 s per refinement pass, 4 workers)
    schedc = f"{out}/sched_cpsat.json"
    if (a.resolve or not os.path.exists(schedc)) and not os.path.exists(f"{out}/cpsat_noschedule"):
        name = f"vscp_{cell}"; sp = f"{XP}/specs_run/{name}.json"; shutil.copy(specf, sp)
        res = f"{XP}/schedules/scheduled_{name}_cpsat_profiled.json"
        if os.path.exists(res): os.remove(res)
        sh(ENV + f"cd {XP} && XPURT_CPSAT_WARM=best XPURT_CPSAT_FALLBACK=hint XPURT_CPSAT_WORKERS=4 XPURT_CPSAT_PYTHON=$PY flock /scratch2/dima/vsros_sweep/.solve_lock nice -n 10 $PY scripts/run_xpurt_schedule.py "
                 f"--networks-json {sp} --solver cpsat --cpsat-time-limit 120 --profiled --core-time-price auto "
                 f"> {out}/solve_cpsat.log 2>&1")
        if os.path.exists(res):
            shutil.copy(res, schedc)
            print(f"[{cell}] cpsat solved: " + sh(f"grep -iE 'Makespan \\(non-periodic\\)|warm start|status' {out}/solve_cpsat.log | tail -3").stdout.replace("\n", " | ")[:300])
        else:
            open(f"{out}/cpsat_noschedule", "w").write("no schedule within the cap (A2)\n"); print(f"[{cell}] cpsat NO SCHEDULE")
        for f in glob.glob(f"{XP}/plots/*{name}*"): os.remove(f)
    if os.path.exists(f"{out}/solve_cpsat.log"):        # A4: per-cell solve status
        lg = open(f"{out}/solve_cpsat.log", errors="replace").read()
        st = ("fallback" if "FALLBACK to the hint" in lg else
              "OPTIMAL" if "status=OPTIMAL" in lg else "FEASIBLE" if "status=FEASIBLE" in lg else "no schedule")
        open(f"{out}/cpsat_status", "w").write(st + "\n")
    pl = placement(spec, a.cfg)
    json.dump(pl, open(f"{out}/ros_placement.json", "w"), indent=1)
    with open(f"{out}/ros_cfg.txt", "w") as f:
        for n, v in spec["networks"].items():
            per = v.get("period", 0.0); win = v.get("window_duration", 0.0)
            f.write(f"net {n} {pl[n]['kind']} {pl[n]['cpu']} {per * 1000.0:.3f} {v.get('num_instances', 1)} {win * 1000.0:.3f}\n")
    if not a.no_build:
        for name, sc in (("xpurt", sched), ("xpcp", schedc), ("thr", sched)):
            if os.path.exists(f"{out}/bin_{name}") or not os.path.exists(sc): continue
            if name == "thr" and os.path.exists(f"{out}/ros2_fam.md5"): continue
            r = sh(f"{VS}/scripts/build.sh {cell} {name} {sc} {nets} {H}")
            print("  " + (r.stdout.strip().split("\n")[-1] if r.stdout.strip() else r.stderr[-400:]), flush=True)
    est = max(8, int(3 + 2 * H / 1000.0) + 4)
    plan = {"point": cell, "arms": [
        {"name": "xpurt", "bin": f"{out}/bin_xpurt", "env": ["XPURT_CYCLES=1"], "est_s": est, "limit_s": est + 40,
         "cmd": f"{W} {est + 30} vsros -- taskset -c 0-7 ./bin"},
        *([{"name": "xpcp", "bin": f"{out}/bin_xpcp", "env": ["XPURT_CYCLES=1"], "est_s": est, "limit_s": est + 40,
            "cmd": f"{W} {est + 30} vsros -- taskset -c 0-7 ./bin"}] if os.path.exists(f"{out}/bin_xpcp") else []),
        {"name": "ros", "cfg": f"{out}/ros_cfg.txt", "env": [], "est_s": est + 3, "limit_s": est + 40,
         "cmd": f"{RB}/run_ros.sh {RB}/bins/{cell}"}]}
    json.dump(plan, open(f"{out}/plan.json", "w"), indent=1)
    print(f"[{cell}] plan: {out}/plan.json; ROS placement: " + ", ".join(f"{n}->{v['kind']}{v['cpu']}" for n, v in pl.items()))


if __name__ == "__main__":
    main()
