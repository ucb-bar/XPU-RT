#!/usr/bin/env python3
"""power-pareto: Pareto fronts of the case-study modes at fixed fidelity (placement variants) and the joint fidelity x
placement grid (the mode's XPU-RT navigation ladder at the design speed x placement), solved with XPU-RT CP-SAT and
priced with the profiled per-node power.

  fixed   per mode table of the pro arm at 2.0 m/s (E R3 25 Hz, V R3 25 Hz + support 5 Hz, G R3 25 Hz + MPC, X both):
          mpc in {S, G, B4} (G / X) x map in {L, B, G} x vad in {L, B}
  eps     free placement (every alternative offered), CP-SAT makespan objective under the profiled dynamic mean power
          cap eps (epsilon-constraint sweep)
  joint   ladder entries of the 2.0 m/s request (gen_plan_case.ladder) x mpc in {S, G, B4}, map / vad at L
Metrics per point: planned navigation response (frame -> ViPlanner end, max over the table), student / MPC / support
response, schedule makespan, NPU / A78C / GPU utilisation, util-cap status, profiled power (table: pp_power, form
chosen) and the fitted C773 model's power (schedule_power, power_source fitted).
  pp_pareto.py fixed|eps|joint [--jobs 6] -> results/pareto_<what>.json"""
import concurrent.futures as CF
import itertools, json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import pp_solve as S  # noqa: E402
import pp_power as PP  # noqa: E402
sys.path.insert(0, "/scratch2/dima/power_pareto/XPU-RT/runtime/walker/tools/case_tables")
sys.path.insert(0, "/scratch2/dima/power_pareto/XPU-RT/runtime/walker/tools/loco_compound")
import gen_plan_case as GP  # noqa: E402

V = "/scratch2/dima/power_pareto"
MODES = {"E": "E_R3_25_0", "V": "V_R3_25_5", "G": "G_R3_25_0", "X": "X_R3_25_5"}


def metrics(tag):
    O = f"{S.SOLVE}/{tag}"
    if not os.path.exists(f"{O}/planned.json") and os.path.exists(f"{O}/sched.json") and os.path.exists(f"{O}/power.json"):
        D = json.load(open(f"{O}/sched.json"))["dispatches"]
        import collections
        mix = collections.Counter("S" if "+" in v["hardware_target"] else v["hardware_target"].split("#")[0]
                                  for v in D.values() if v["job_name"].startswith("mpc"))
        pw = json.load(open(f"{O}/power.json"))
        return {"tag": tag, "plans": True, "table": False, "mpc_mix": dict(mix), "P_spec_W": pw["P_W"],
                "P_fitted_W": None, "P_W": pw["P_W"], "nav_ms": None, "mpc_ms": None,
                "makespan_ms": round(max(v["start_time"] + v["duration"] for v in D.values()), 3)}
    if not os.path.exists(f"{O}/cpsat.table") or not os.path.exists(f"{O}/planned.json"):
        return {"tag": tag, "plans": False}
    pl = json.load(open(f"{O}/planned.json"))
    pw = json.load(open(f"{O}/power.json"))
    tp = PP.table_power(f"{O}/cpsat.table", "case", "chosen", detail=True)
    try:
        import compound as K
        import xw_table as xt
        T = xt.read_table(f"{O}/cpsat.table")
        if any(n["model"] == "v4m3" for n in T["nodes"]):
            fitted_tab = None                               # the fitted model has no CPU-form MPC energy
        else:
            fitted_tab = K.table_power(T)[0]
    except Exception:   # noqa: BLE001
        fitted_tab = None
    nav = pl.get("vipl", {})
    g = lambda n, k: (pl.get(n) or {}).get(k)
    mpcn = "mpc" if "mpc" in pl else ("mpcg" if "mpcg" in pl else None)
    return {"tag": tag, "plans": True, "nav_ms": nav.get("planned_max_ms"), "nav_misses": nav.get("planned_misses"),
            "stu_ms": g("stu", "planned_max_ms"), "mpc_ms": g(mpcn, "planned_max_ms") if mpcn else None, "sup_ms": g("sup", "planned_max_ms"),
            "map_ms": g("map", "planned_max_ms"), "vad_ms": g("vad", "planned_max_ms"),
            "makespan_ms": pl.get("_makespan_ms"), "busy": pl.get("_planned_busy_ms_per_hyper"),
            "misses": sum((v or {}).get("planned_misses", 0) for k, v in pl.items() if not k.startswith("_")),
            "P_W": tp["P_W"], "P_detail": tp, "P_spec_W": pw["P_W"], "P_fitted_W": fitted_tab}


def run(job):
    cfg, pl, eps = job
    tag, rc = S.solve(cfg, pl, eps)
    m = metrics(tag)
    m.update(cfg=cfg, placement=pl, eps=eps, rc=rc)
    return m


def main():
    what = sys.argv[1]
    nj = int(sys.argv[sys.argv.index("--jobs") + 1]) if "--jobs" in sys.argv else 6
    jobs = []
    if what == "fixed":
        for m, cfg in MODES.items():
            mp = ["S", "G", "B4"] if m in "GX" else [None]
            for a, b, c in itertools.product(mp, ["L", "B", "G"], ["L", "B"]):
                pl = {"map": b, "vad": c}
                if a:
                    pl["mpc"] = a
                jobs.append((cfg, pl, None))
    elif what == "eps":
        for m, cfg in [(m, c) for m, c in MODES.items() if m in "GX"]:
            free = {"map": "L", "vad": "L"}
            if m in "GX":
                free["mpc"] = "free"
            jobs.append((cfg, free, None))
            for e in [x / 10 for x in range(72, 50, -1)]:
                jobs.append((cfg, free, e))
    elif what == "joint":
        for m in MODES:
            req = GP.request(2.0, m)
            for e in GP.ladder(req):
                cfg = GP.cfg(m, e)
                for a in (["S", "G", "B4"] if m in "GX" else [None]):
                    pl = {"map": "L", "vad": "L"}
                    if a:
                        pl["mpc"] = a
                    jobs.append((cfg, pl, None))
    with CF.ThreadPoolExecutor(nj) as ex:
        res = list(ex.map(run, jobs))
    json.dump(res, open(f"{V}/results/pareto_{what}.json", "w"), indent=1)
    for r in res:
        print(r["tag"], r.get("plans"), r.get("nav_ms"), r.get("mpc_ms"), r.get("P_W"), r.get("P_fitted_W"))


if __name__ == "__main__":
    main()
