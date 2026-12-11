#!/usr/bin/env python3
"""k3loco_solve.py OUTDIR [--mode M2] [--solver cpsat] [--time-limit 600]: one loco-hybrid K3 mode table solved with the
XPU-RT scheduler (CP-SAT), as VENTUNO's scenario-1 tables (runtime/walker/tools/vq_integ/mk_s1.py + solve.sh), instead of
mk_k3loco.py's hand-placed entries.

K3 device model (the K3 timing loop's planner kinds): X = X100 cores 0-7 (XPU-RT machine kind cpu_p), A = A100 cores 8-15
(cpu_e), team widths 1 / 2 / 4 / 8 on each. Profiles (ms per job, one group per model, every number measured on the K3 in
the walker or the port sweeps, ModelBlaster notes/k3_rocky/REPORT.md):
  stu  ft_T3 fp16 2-step ddpm, back to back (REPORT 1c A2)        X 18.86 / 10.20 / 5.93 / 3.69, A 23.44 / 12.45 / 7.03 / 4.54
  map  emap 106x60 -> 101 at 4 cm, one thread (the walker's emap form; REPORT 3b A2)  X 1.28, A 3.10
  mpc  gmpc N256 H25 nd2 (M2; REPORT 2 A2)                        X 92 / 47 / 25 / 13.3, A 356 / 182 / 95 / 51
Workload (MODES_V4 M2_mpc_lo): hyperperiod 100 ms; stu and mpc every 20 ms, map every 100 ms; deadline = period (as VQ).
The schedule becomes an MMTABLE with xw_vq_devices.table (its VQ hart mapping swapped for the K3's); the MPC entries'
deadline is then set to 2 periods, the walker's --shed drop point of the hand-placed tables, so runs compare like for like.

Writes OUTDIR/k3loco_<mode>.{prof,groups,wl,spec}.json, gen/, sched_<solver>.json, solve_<solver>.log, the table
OUTDIR/m3_M2_mpc_lo.table and planned.json (xw_vq_devices.predict)."""
import argparse, json, os, re, shutil, subprocess, sys

XPU = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../.."))
sys.path.insert(0, f"{XPU}/runtime/walker/tools")
import xw_vq_devices as V  # noqa: E402
import xw_table as xt  # noqa: E402

TARGET = "k3"
KINDS = {"X": {"mach": "cpu_p", "hw": "k3_x100", "harts": list(range(8)), "widths": (1, 2, 4, 8)},
         "A": {"mach": "cpu_e", "hw": "k3_a100", "harts": list(range(8, 16)), "widths": (1, 2, 4, 8)}}
PROF = {"stu": {"X": {"1": [18.86], "2": [10.20], "4": [5.93], "8": [3.69]}, "A": {"1": [23.44], "2": [12.45], "4": [7.03], "8": [4.54]}},
        "map": {"X": {"1": [1.28]}, "A": {"1": [3.10]}},
        "mpc": {"X": {"1": [92.0], "2": [47.0], "4": [25.0], "8": [13.3]}, "A": {"1": [356.0], "2": [182.0], "4": [95.0], "8": [51.0]}},
        "_src": "ModelBlaster notes/k3_rocky/REPORT.md: 1c A2 (stu fp16), 3b A2 106x60/101 (map, 1 thread), 2 A2 c2 (mpc N256 H25 nd2)"}
GROUPS = {"stu": {"groups": [[0, 373]]}, "map": {"groups": [[0, 1]]}, "mpc2": {"groups": [[0, 1]]}}
MPC3 = {"X": {"1": [183.0], "2": [93.0], "4": [48.0], "8": [26.0]}, "A": {"1": [710.0], "2": [363.0], "4": [188.0], "8": [101.0]}}  # REPORT 2 c1 N256 H25 nd4
MODES = {"M2": dict(table="m3_M2_mpc_lo.table", H=100.0, nets={"stu": 20.0, "map": 100.0, "mpc": 20.0}, model={"mpc": "mpc2"}),
         "M3": dict(table="m4_M3_mpc_hi.table", H=100.0, nets={"stu": 20.0, "map": 100.0, "mpc": 20.0}, model={"mpc": "mpc3"}, prof={"mpc": MPC3})}
GROUPS["mpc3"] = {"groups": [[0, 1]]}
# Depth Anything V2 Metric-Outdoor-Small. Default: the 280x378 mixed int8 / fp16 plan (Dima's k3_fp16 da2 mixed, md5
# e20be8a0) with its 12 op groups and profile (--da2-prof / --da2-groups: profile.json / groups.json of mm_tools; the
# defaults are XPU-RT data/k3_mmkopt, k3-kernopt2 kernels). The K3 forest's 252x448 fp16 port: forestdog_data/k3/mm/p2.
DA2_PROF = f"{XPU}/data/k3_mmkopt/profile_iso.json"; DA2_GROUPS = f"{XPU}/data/k3_mmkopt/groups.json"
def _da2():
    p = json.load(open(DA2_PROF))["profile"]["da2"]
    return {k: {w: p[k][w] for w in ("1", "2", "4", "8")} for k in ("X", "A")}, json.load(open(DA2_GROUPS))["da2"]["groups"]
MODES["M3D"] = dict(table="m4_M3_mpc_hi.table", H=500.0, nets={"stu": 20.0, "map": 500.0, "mpc": 20.0, "da2": 500.0}, model={"mpc": "mpc3"},
                    prof={"mpc": MPC3}, da2=True)
MODES["M2D"] = dict(table="m3_M2_mpc_lo.table", H=500.0, nets={"stu": 20.0, "map": 500.0, "mpc": 20.0, "da2": 500.0}, model={"mpc": "mpc2"},
                    da2=True)


def k3_devices():
    """swap xw_vq_devices' VENTUNO device model for the K3's (module globals its gen / spec / table read)"""
    V.KINDS = KINDS; V.TARGET = TARGET
    V.MACH2K = {v["mach"].upper(): k for k, v in KINDS.items()}
    V.hart_kind = lambda h: "A" if h >= 8 else "X"
    V.entry_kind = lambda harts: V.hart_kind(harts[0])
    def machine_hart(m):
        k, i = re.match(r"(CPU_P|CPU_E)#(\d+)", m).groups()
        return KINDS[V.MACH2K[k]]["harts"][int(i)]
    V.machine_hart = machine_hart


def gen(P, out):
    """the profile tree (xw_vq_devices.gen with the K3 widths 1..8): one dispatch per op group, a chain"""
    for node, byk in P.items():
        if node.startswith("_"): continue
        nG = max(len(v) for d in byk.values() for v in d.values())
        d = f"{out}/vmfb/{node}/{TARGET}/xrt/{node}.int8"; os.makedirs(d, exist_ok=True)
        disp = {f"dispatch_{g}": {"id": g, "ordinal": 1, "total": 1, "dependencies": [f"dispatch_{g - 1}"] if g else []}
                for g in range(nG)}
        json.dump({"dot_file": "", "dispatches": disp}, open(f"{d}/{node}.int8_dispatch_graph.json", "w"), indent=1)
        for kind, K in KINDS.items():
            for w in range(1, 9):
                ms = byk.get(kind, {}).get(str(w)) if w in K["widths"] else None
                ms = ms if ms and len(ms) == nG else [V.SENTINEL_MS] * nG
                topo = "topo_" + "_".join(str(i) for i in range(w))
                pd = f"{out}/profile/{K['hw']}/{TARGET}/{node}/{node}.int8/{node}_{TARGET}_{K['hw']}_{node}.int8/{topo}"
                os.makedirs(pd, exist_ok=True)
                with open(f"{pd}/results.csv", "w") as f:
                    f.write("dispatch_id,module_name,vmfb_path,mlir_path,mean_time,mean_unit,mean_time_ns,returncode,"
                            "log_path,source,op,shape,cycles,cycles_n,cycles_cv_pct,implementation\n")
                    for g, t in enumerate(ms):
                        f.write(f"{g},{node}$dispatch_{g}_{K['hw']}_walker_group,,,{t:.6f},ms,{t * 1e6:.1f},0,,k3,"
                                f"walker_group,node={node} group={g},0,3,0,xw_interp\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("out"); ap.add_argument("--mode", default="M2", choices=list(MODES))
    ap.add_argument("--solver", default="cpsat"); ap.add_argument("--time-limit", type=int, default=600)
    ap.add_argument("--py", default="/scratch2/dima/k3_rt/venv/bin/python", help="python with the XPU-RT scheduler deps (ortools)")
    ap.add_argument("--mpc-dl-periods", type=float, default=2.0)
    ap.add_argument("--mpc-x8-ms", type=float, default=None, help="the MPC's time on 8 X100 cores (default: the port bench, REPORT 2 A2), "
                    "e.g. the walker's measured plan time")
    ap.add_argument("--da2-period", type=float, default=None, help="M2D: the depth model's period (ms; default 500 = 2 Hz)")
    ap.add_argument("--da2-prof", default=None); ap.add_argument("--da2-groups", default=None)
    ap.add_argument("--mix-kinds", action="store_true", help="let one job's op groups run on different core kinds (X100 / A100)")
    ap.add_argument("--mpc-window-periods", type=float, default=1.0, help="the MPC's deadline in the solve, in periods (1 = deadline = period, as VQ)")
    a = ap.parse_args()
    k3_devices()
    M = MODES[a.mode]; O = os.path.abspath(a.out); os.makedirs(O, exist_ok=True)
    name = f"k3loco_{a.mode}"
    global DA2_PROF, DA2_GROUPS
    DA2_PROF, DA2_GROUPS = a.da2_prof or DA2_PROF, a.da2_groups or DA2_GROUPS
    if M.get("da2") and a.da2_period:
        M = dict(M, nets=dict(M["nets"], da2=a.da2_period, map=a.da2_period), H=float(max(a.da2_period, M["H"])))
    if M.get("da2"):
        PROF["da2"], g = _da2(); GROUPS["da2"] = {"groups": g}
        PROF["_src"] += f"; da2 {DA2_PROF} ({len(g)} op groups, {DA2_GROUPS})"
    P = {n: (M.get("prof") or {}).get(n, PROF[n]) for n in M["nets"]}; P["_src"] = PROF["_src"]
    if a.mpc_x8_ms is not None:
        P["mpc"] = json.loads(json.dumps(P["mpc"])); P["mpc"]["X"]["8"] = [a.mpc_x8_ms]
        P["_src"] += f"; mpc on 8 X100 set to {a.mpc_x8_ms} ms (--mpc-x8-ms)"
    json.dump(P, open(f"{O}/{name}.prof.json", "w"), indent=1); json.dump(GROUPS, open(f"{O}/{name}.groups.json", "w"), indent=1)
    shutil.rmtree(f"{O}/gen", ignore_errors=True); gen(P, f"{O}/gen")
    wl = {"_comment": f"k3-rocky loco-hybrid {a.mode} (MODES_V4) on the K3, deadlines = periods", "hyperperiod_ms": M["H"],
          "scheduler": {"random_seed": 42, "solver_verbosity": 1, "time_limit": a.time_limit, "cpsat_time_limit": float(a.time_limit),
                        "use_profiled": True, "prune_periodic": False, "restrict_makespan_to_nonperiodic": False,
                        "machine_combination_mode": "shard", "enable_impls": False, "enforce_same_processor_combinations": not a.mix_kinds},
          "networks": {n: {"id": i, "period": p, "window_duration": p * (a.mpc_window_periods if n == "mpc" else 1.0)}
                       for i, (n, p) in enumerate(M["nets"].items())}, "edges": []}
    json.dump(wl, open(f"{O}/{name}.wl.json", "w"), indent=1)
    S = V.spec(f"{O}/{name}.wl.json", f"{O}/gen", f"{O}/{name}.spec.json")
    S["hardware"].pop("serial_devices", None); json.dump(S, open(f"{O}/{name}.spec.json", "w"), indent=1)
    env = dict(os.environ, OMP_NUM_THREADS="1", XPURT_UNSUPPORTED_PENALTY_MS="100000", PYTHONHASHSEED="0", MPLBACKEND="Agg",
               XPURT_CODEGEN_CONTRACT=f"{XPU}/data/k3_mmkopt/contract_k3ir_mm.json", XPURT_GEN_ROOT=f"{O}/gen")
    cmd = [a.py, "scripts/run_xpurt_schedule.py", "--networks-json", f"{O}/{name}.spec.json", "--solver", a.solver, "--profiled",
           "--core-time-price", "auto"]                       # as VQ solve.sh
    if a.solver == "cpsat":
        env.update(XPURT_CPSAT_WORKERS="1", XPURT_CPSAT_PYTHON=a.py)   # one worker: the same table every solve; cmd += ["--cpsat-time-limit", str(a.time_limit)]
    R = f"{XPU}/schedules/scheduled_{name}.spec_{a.solver}_profiled.json"
    if os.path.exists(R): os.remove(R)
    with open(f"{O}/solve_{a.solver}.log", "w") as lg:
        rc = subprocess.call(cmd, cwd=XPU, env=env, stdout=lg, stderr=subprocess.STDOUT)
    if rc or not os.path.exists(R):
        sys.exit(f"solve failed (rc {rc}); see {O}/solve_{a.solver}.log")
    shutil.move(R, f"{O}/sched_{a.solver}.json")
    for p in [f"{XPU}/plots/{name}.spec_{a.solver}_profiled.png"]:
        if os.path.exists(p): shutil.move(p, f"{O}/sched_{a.solver}_planned.png")
    T = f"{O}/{M['table']}"
    ents = V.table(f"{O}/sched_{a.solver}.json", S, GROUPS, T, 50, 0, M["model"],
                   comment=f"k3-rocky {a.mode}: XPU-RT {a.solver} schedule ({name}.prof.json; MPC deadline {a.mpc_dl_periods} periods = walker --shed)")
    mi = list(S["networks"]).index("mpc") if "mpc" in S["networks"] else None
    if mi is not None:                                   # the walker's drop point, as mk_k3loco --mpc-dl-periods
        P_ = S["networks"]["mpc"]["period"]
        for e in ents:
            if e.node == "mpc": e.dl = e.rel + a.mpc_dl_periods * P_
        njobs = len({(e.node, e.inst) for e in ents})
        xt.write_table(T, S["hyperperiod_ms"], 50, 0, 0.0, V.nodelist(S, M["model"]), njobs, ents,
                       comment=f"k3-rocky {a.mode}: XPU-RT {a.solver} schedule; MPC deadline {a.mpc_dl_periods} periods (walker --shed)")
    pl = V.predict(T); json.dump(pl, open(f"{O}/planned.json", "w"), indent=1)
    print(json.dumps(pl, indent=1))
    for e in sorted(ents, key=lambda e: (e.node, e.inst)):
        print(f"  {e.node}{e.inst}: start {e.start:7.3f} dur {e.dur:6.2f} cpus {e.cpus}")
    print("table", T)


if __name__ == "__main__":
    main()
