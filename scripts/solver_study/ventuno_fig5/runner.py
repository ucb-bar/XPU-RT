"""One (arm, workload, solver) solve on the K3, evaluated like the Figure-5 sweep.

Port of qnn_models/flow_c/sweeps/qrb5165_sched_algo_sweep10_*/scripts/sweep10_runner.py: same solvers (cpsat:warm =
heft_edf hint, cpsat:warmbest = best-of-six hint), same timing (solver call only) and scoring
(schedule_decoder.evaluate: predicted aperiodic makespan + periodic window misses). K3 changes: the profile target and
kinds come from the spec (spacemit_k3, ime_k3_x100 / ime_k3_a100), and machine combinations follow the spec's
scheduler.machine_combination_mode (singletons or shard) instead of the default prefix groups.
"""
import argparse, json, os, sys, time
import numpy as np

CODE = os.environ["XPURT_CODE_ROOT"]; DATA = os.environ["XPURT_DATA_ROOT"]
sys.path.insert(0, CODE); sys.path.insert(0, os.path.join(CODE, "xpu-rt"))
from workload_factory import create_workload_from_network_hierarchy, build_machine_combinations
from profile_loader import load_profiled_processing_times
from schedule_decoder import DecoderContext, evaluate
import greedy_scheduler as gs
import metaheuristics as mh

FAST = (gs.greedy_schedule, gs.greedy_periodic_schedule, gs.greedy_reserved_schedule,
        gs.decomposed_schedule, mh.heft_schedule, mh.heft_edf_schedule)


def build(spec_path):
    nd = json.load(open(spec_path)); hw = nd["hardware"]
    mode = nd.get("scheduler", {}).get("machine_combination_mode", "prefix")
    machines, combos = build_machine_combinations({k.upper(): v for k, v in hw["machines"].items() if v}, mode=mode)
    phw = {k.lower(): v for k, v in hw["profile_hw"].items()}
    combo_hw = [phw[c[0].split("#")[0].lower()] for c in combos]
    tt = np.zeros((len(machines), len(machines)))
    prof = hw.get("profile", {})
    pt, *_ = load_profiled_processing_times(
        networks=nd["networks"], repo_base_path=DATA, machine_combinations=combos, combo_hw=combo_hw,
        profile_target=prof.get("target", "spacemit_k3"), cpu_p_profile_hw=phw.get("cpu_p"),
        cpu_e_profile_hw=phw.get("cpu_e"), rng=np.random.default_rng(42),
        p_core_speedup=float(hw.get("p_core_speedup", 1.0)), topo_tag_override=None,
        gen_root=prof.get("gen_root", "gen"))
    w = create_workload_from_network_hierarchy(
        networks_data=nd, repo_base_path=DATA, machines=machines, transfer_times=tt,
        p_core_speedup=float(hw.get("p_core_speedup", 1.0)), random_seed=42, processing_times=pt,
        machine_combinations=combos)
    return w, nd


def best_fast(w):
    c = DecoderContext(w); cands = []
    for f in FAST:
        try:
            t, al = f(w); o, ms, _ = evaluate(c, t, al, True)
            cands.append(((1 if ms > 0 else 0, ms, o), (t, al)))
        except Exception:
            continue
    cands.sort(key=lambda x: x[0])
    return cands[0][1] if cands else None


def make_solver(name, budget, cpsat_time, workers, seed=0):
    m = {"greedy": gs.greedy_schedule, "greedy_periodic": gs.greedy_periodic_schedule,
         "greedy_reserved": gs.greedy_reserved_schedule, "decomposed": gs.decomposed_schedule,
         "heft": mh.heft_schedule, "heft_edf": mh.heft_edf_schedule}
    if name in m: return m[name]
    if name == "best-of-fast": return best_fast
    if name == "pso": return lambda w: mh.pso_schedule(w, time_budget=budget, seed=seed)
    if name == "sa": return lambda w: mh.sa_schedule(w, time_budget=budget, seed=seed)
    from cpsat_scheduler import cpsat_schedule
    if name == "cpsat": return lambda w: cpsat_schedule(w, time_limit=cpsat_time, workers=workers, random_seed=seed)
    if name == "cpsat:warm":
        return lambda w: cpsat_schedule(w, time_limit=cpsat_time, workers=workers, random_seed=seed,
                                        warm_start=mh.heft_edf_schedule(w))
    if name == "cpsat:warmbest":
        return lambda w: cpsat_schedule(w, time_limit=cpsat_time, workers=workers, random_seed=seed,
                                        warm_start=best_fast(w))
    # Slack-objective CP-SAT (xpu-rt/_cpsat_solve.py): same 60 s budget, split between the makespan stage and the
    # lexicographic absolute-slack stages; cpsat:robust adds a 1.2x guard band on every op's core reservation.
    if name in ("cpsat:slack", "cpsat:robust"):
        os.environ.update(XPURT_CPSAT_OBJECTIVE="slack_lex", XPURT_CPSAT_SLACK_UNIT="abs",
                          XPURT_CPSAT_GUARD="1.2" if name == "cpsat:robust" else "1.0")
        return lambda w: cpsat_schedule(w, time_limit=cpsat_time, workers=workers, random_seed=seed)
    raise ValueError(name)


def main():
    ap = argparse.ArgumentParser()
    for k in ("--arm", "--name", "--solver", "--out"): ap.add_argument(k, required=True)
    ap.add_argument("--budget", type=float, default=20.0); ap.add_argument("--cpsat-time", type=float, default=60.0)
    ap.add_argument("--cpsat-workers", type=int, default=4)
    a = ap.parse_args()
    rec = dict(arm=a.arm, workload=a.name, solver=a.solver)
    spec = os.path.join(DATA, "data", "toplevel", a.arm, a.name + ".json")
    try:
        t0 = time.perf_counter(); w, nd = build(spec); rec["build_s"] = round(time.perf_counter() - t0, 3)
        ctx = DecoderContext(w)
        rec.update(ops=int(ctx.n), combos=int(ctx.n_combos), periodic_ops=int(ctx.periodic.sum()))
    except Exception as e:
        rec["error"] = f"build: {type(e).__name__}: {e}"; json.dump(rec, open(a.out, "w"), indent=1); return
    fn = make_solver(a.solver, a.budget, a.cpsat_time, a.cpsat_workers)
    t0 = time.perf_counter()
    try:
        t, alpha = fn(w); rec["wall_s"] = round(time.perf_counter() - t0, 3)
        obj, misses, all_end = evaluate(ctx, t, alpha, True)
        rec.update(objective=round(float(obj), 6), all_ops=round(float(all_end), 6), misses=int(misses))
        if a.solver.startswith("cpsat"):
            import cpsat_scheduler; rec["cpsat"] = dict(getattr(cpsat_scheduler, "LAST_SOLVE", {}) or {})
    except Exception as e:
        rec["wall_s"] = round(time.perf_counter() - t0, 3); rec["error"] = f"{type(e).__name__}: {e}"
    json.dump(rec, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
