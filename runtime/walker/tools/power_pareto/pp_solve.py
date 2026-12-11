#!/usr/bin/env python3
"""power-pareto: same-fidelity placement variants of the case-study mode tables, solved with XPU-RT CP-SAT (case-tables
settings: util cap 0.91, periodic hard windows), with planned latencies and the profiled power of each plan.

A variant = case configuration (MODE_RUNG_NAV_SUP, mk_solve_case.py) + placement of the movable nodes:
  mpc  S (split GPU + A78C x4, v4m3@S) | G (GPU, v4m3@G) | B4 (A78C x4, v4m3)          (G / X modes)
  map  L (A55, as the case tables) | B (A78C, one core) | G (GPU, map@G)
  vad  L (A55) | B (A78C)
  free every offered placement at once (CP-SAT picks; for the epsilon-constraint sweep with XPURT_POWER_CONSTRAINTS)
Job times of the alternatives: the energy-profiling harness's in-walker p50 (results/ep/*.json) when measured, else the
estimates in ALT. Name: CFG__mpc-S_map-L_vad-L.
  pp_solve.py CFG [mpc=S,map=L,vad=L] [--eps W] -> solve/NAME/{cpsat.table, planned.json, power.json}"""
import glob, json, os, subprocess, sys, threading
HERE = os.path.dirname(os.path.abspath(__file__))
X = "/scratch2/dima/power_pareto/XPU-RT"
sys.path.insert(0, f"{X}/runtime/walker/tools/case_tables")
sys.path.insert(0, f"{X}/runtime/walker/tools")
sys.path.insert(0, f"{X}/xpu-rt")
import mk_solve_case as MS  # noqa: E402
import power_budget as pb  # noqa: E402

V = "/scratch2/dima/power_pareto"
SOLVE = f"{V}/solve"
PROFILE = f"{V}/results/energy_profile.json"       # aggregated harness output (ep_profile.py)

# fallback job times (ms) of alternatives not yet measured by the harness
ALT = {("mpc", "S"): ("S", "5", 10.28, "v4m3@S"), ("mpc", "G"): ("G", "1", 17.3, "v4m3@G"), ("mpc", "B4"): ("B", "4", 16.4, "v4m3"),
       ("map", "L"): ("L", "1", 2.089, "map"), ("map", "B"): ("B", "1", 1.5, "map"), ("map", "G"): ("G", "1", 2.5, "map@G"),
       ("vad", "L"): ("L", "1", 1.555, "vad"), ("vad", "B"): ("B", "1", 1.2, "vad")}
HARNESS = {("mpc", "S"): "mpc_S", ("mpc", "G"): "mpc_G", ("mpc", "B4"): "mpc_B4", ("map", "L"): "map_L4", ("map", "B"): "map_B2",
           ("map", "G"): "map_G", ("vad", "L"): "vad_L4", ("vad", "B"): "vad_B0"}
DEFAULT = {"mpc": "S", "map": "L", "vad": "L"}
MEASURE = {("mpc", "B4"), ("map", "B"), ("map", "G"), ("vad", "B")}


def eprof():
    return json.load(open(PROFILE)) if os.path.exists(PROFILE) else {"nodes": {}}


def alt_ms(node, pl):
    k, w, ms, model = ALT[(node, pl)]
    h = eprof()["nodes"].get(HARNESS[(node, pl)])
    # the case tables' own planning values stay (split MPC p99 10.28, GPU MPC p50 17.3, map / VAD on the A55s): the
    # harness times replace only the alternatives the case study never planned
    if (node, pl) in MEASURE and h and h.get("job_ms_p50"):
        ms = round(h["job_ms_p50"], 4)
    return k, w, ms, model


def name(cfg, pl):
    return cfg + "__" + "_".join(f"{k}-{pl[k]}" for k in sorted(pl))


def write(cfg, pl, out):
    MS.write(out, cfg)                                   # case profile + workload as written
    prof = json.load(open(f"{out}/prof_{cfg}.json"))
    nodes = {"mpc": "v4m3@S", "mpcg": "v4m3@G"}
    for node in ("mpc", "map", "vad"):
        if node not in prof:
            continue
        choice = pl.get(node, DEFAULT[node])
        opts = [p for (n, p) in ALT if n == node] if choice == "free" else [choice]
        prof[node] = {}
        for p in opts:
            k, w, ms, model = alt_ms(node, p)
            prof[node].setdefault(k, {})[w] = [ms]
            if choice != "free":
                nodes[node] = model
        prof["_src"][node] = f"power-pareto placement {choice}: " + ", ".join(f"{p} {alt_ms(node, p)[2]} ms" for p in opts)
    ep = eprof()
    if ep.get("energy"):                                 # profiled energies -> hardware.power_profile (xw_vq_devices)
        prof["_energy"] = {n: e for n, e in ep["energy"].items() if n in prof}
    nm = name(cfg, pl)
    json.dump(prof, open(f"{SOLVE}/prof_{nm}.json", "w"), indent=1)
    os.replace(f"{out}/wl_{cfg}.json", f"{SOLVE}/wl_{nm}.json")
    os.remove(f"{out}/prof_{cfg}.json")
    return nm, ",".join(f"{k}={v}" for k, v in nodes.items())


def solve(cfg, pl, eps=None, peak=None):
    os.makedirs(SOLVE, exist_ok=True)
    tmp = f"{SOLVE}/_w_{os.getpid()}_{threading.get_ident()}"
    os.makedirs(tmp, exist_ok=True)
    nm, nodes = write(cfg, pl, tmp)
    os.rmdir(tmp)
    tag = nm + (f"__eps{eps:g}" if eps is not None else "") + (f"__peak{peak:g}" if peak is not None else "")
    env = dict(os.environ, NODES=nodes, PP_PROF=nm)
    if eps is not None or peak is not None:
        env["PP_EPS"] = "" if eps is None else f"{eps:g}"
        env["PP_PEAK"] = "" if peak is None else f"{peak:g}"
    r = subprocess.run(["bash", f"{V}/scripts/solve_pp.sh", tag], capture_output=True, text=True, env=env)
    open(f"{SOLVE}/{tag}.solve.out", "w").write(r.stdout + r.stderr)
    return tag, r.returncode


if __name__ == "__main__":
    cfg = sys.argv[1]
    pl = dict(DEFAULT)
    if len(sys.argv) > 2 and "=" in sys.argv[2]:
        pl.update(dict(x.split("=") for x in sys.argv[2].split(",")))
    eps = float(sys.argv[sys.argv.index("--eps") + 1]) if "--eps" in sys.argv else None
    peak = float(sys.argv[sys.argv.index("--peak") + 1]) if "--peak" in sys.argv else None
    print(solve(cfg, pl, eps, peak))
