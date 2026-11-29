#!/usr/bin/env python3
"""vsros_sweep K3: family specs by the K1 panel's rule (PREDECLARE A1).

Periods verbatim from the FireSim wl_sweep hetero specs (3net from the K1 3net spec: mlp_control 10 ms, dronet 20 ms,
yolov8_nano aperiodic); horizon H = 1.3 x single-core serial time of the aperiodic work on the fastest K3 kind
(sum over aperiodic networks of min over kinds of the width-1 profile total); tight_loop_hot keeps 16.757 ms;
num_instances = ceil(H / period). Writes specs/<family>_<cfg>.json and the dispatch graphs into gen_vs/vmfb.

  mkspecs.py [--cfg full|half] [--families a,b]
"""
import argparse, csv, glob, json, math, os, subprocess, sys
VS = "/scratch2/dima/vsros_sweep/k3"; XP = f"{VS}/xpurt"; MB = f"{VS}/modelblaster"
WL = "/scratch2/dima/xpurt_clean/XPU-RT/data/toplevel/wl_sweep"
GEN = "gen_vs"
FAMS = ["3net", "bimodal", "control_mix", "depth_contended", "perception_heavy", "saturation", "scale_ladder",
        "tight_loop_hot", "vint_intro", "vint_multi"]
CFGS = {"full": (8, 8), "half": (4, 4)}
CAL = json.load(open("/scratch2/dima/k3_ros2/inputs/handoff_k3m.json"))


def w1_total(m, hw):
    f = sorted(glob.glob(f"{XP}/{GEN}/profile/{hw}/spacemit_k3/{m}/{m}.int8/*/topo_0/results.csv"))
    if not f:
        return None
    return sum(float(r["mean_time_ns"]) for r in csv.DictReader(open(f[-1]))) / 1e6


def serial(m):
    c = [w1_total(m, hw) for hw in ("ime_k3_x100", "ime_k3_a100")]
    c = [x for x in c if x is not None]
    return min(c) if c else None


def family(fam):
    """[(net, period|None)], edges"""
    if fam == "3net":
        return [("mlp_control", 10.0), ("dronet", 20.0), ("yolov8_nano", None)], []
    d = json.load(open(f"{WL}/networks_{fam}_hetero.json"))
    return [(n, v.get("period")) for n, v in d["networks"].items()], d.get("edges", [])


def emit_graph(m):
    out = f"{XP}/{GEN}/vmfb/{m}/spacemit_k3/rvv_k3/{m}.int8/{m}.int8_dispatch_graph.json"
    if os.path.exists(out):
        return out
    ir = f"{MB}/build/k3/{m}/int8/graph.json"
    if not os.path.exists(ir):
        raise SystemExit(f"no IR {ir}")
    env = dict(os.environ, PYTHONPATH=f"{MB}/src:{MB}")
    subprocess.run([os.environ.get("PY", sys.executable), "-m", "pipeline.emit_dispatch_graph", "--ir", ir,
                    "--out-root", f"{XP}/{GEN}/vmfb", "--target", "spacemit_k3", "--hw", "rvv_k3"],
                   check=True, cwd=MB, env=env)
    # stage the IR next to the build (build_arm uses build/k3_stage/<m>/int8)
    st = f"{MB}/build/k3_stage/{m}/int8"
    os.makedirs(st, exist_ok=True)
    subprocess.run(f"cp -r {MB}/build/k3/{m}/int8/. {st}/", shell=True, check=True)
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--cfg", default="full"); ap.add_argument("--families", default="")
    a = ap.parse_args()
    os.makedirs(f"{VS}/specs", exist_ok=True)
    p, e = CFGS[a.cfg]
    for fam in (a.families.split(",") if a.families else FAMS):
        nets, edges = family(fam)
        miss = [n for n, _ in nets if serial(n) is None]
        if miss:
            print(f"{fam:18s} PENDING: no K3 profile for {miss}"); continue
        aper = [n for n, per in nets if per is None]
        ser = sum(serial(n) for n in aper)
        if fam == "tight_loop_hot":
            H, src = 16.757, "FireSim horizon verbatim (as on K1; the 1.3x rule makes the periodic set infeasible)"
        else:
            H, src = round(1.3 * ser, 3), f"1.3 x K3 single-core serial aperiodic time {ser:.3f} ms (fastest kind)"
        out, i = {}, 0
        for n, per in sorted([x for x in nets if x[1] is not None], key=lambda x: x[1]) + [x for x in nets if x[1] is None]:
            ent = {"id": i, "identifier": n, "dispatch_deps_path": os.path.relpath(emit_graph(n), XP)}
            if per is not None:
                ent.update(period=per, window_duration=per, num_instances=math.ceil(H / per - 1e-9))
            out[n] = ent; i += 1
        spec = {
            "_comment": f"vsros_sweep: family '{fam}' on the K3 config '{a.cfg}' ({p} X100 + {e} A100). Networks and "
                        f"periods verbatim from the FireSim wl_sweep spec; horizon K3-specific (PREDECLARE A1).",
            "horizon_ms": H, "horizon_note": src, "hyperperiod_ms": H,
            "hardware": {"machines": {"cpu_p": p, "cpu_e": e},
                         "profile_hw": {"cpu_p": "ime_k3_x100", "cpu_e": "ime_k3_a100"},
                         "profile": {"target": "spacemit_k3", "topo_tag_override": False, "gen_root": GEN},
                         "p_core_speedup": 1.0},
            "scheduler": {"random_seed": 42, "solver_verbosity": 1, "time_limit": 120, "cpsat_time_limit": 120.0,
                          "cpsat_workers": 4, "use_profiled": True, "prune_periodic": True,
                          "restrict_makespan_to_nonperiodic": True, "machine_combination_mode": "shard",
                          "enable_impls": False, "enforce_same_processor_combinations": True,
                          "handoff_ms": {
                              "cpu_e": {"cpu_e": CAL["same_kind_ms"]["CPU_E"], "cpu_p": CAL["cross_kind_ms"]["CPU_E->CPU_P"]},
                              "cpu_p": {"cpu_p": CAL["same_kind_ms"]["CPU_P"], "cpu_e": CAL["cross_kind_ms"]["CPU_P->CPU_E"]}}},
            "networks": out, "edges": edges}
        f = f"{VS}/specs/{fam}_{a.cfg}.json"
        json.dump(spec, open(f, "w"), indent=1)
        print(f"{fam:18s} H={H:9.3f}  " + "  ".join(f"{n}:{v.get('num_instances', 'APER')}" for n, v in out.items()))


if __name__ == "__main__":
    main()
