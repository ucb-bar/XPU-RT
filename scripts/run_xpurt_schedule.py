"""
Scheduling script for IREE dispatch graphs from hierarchical network dependencies.
Parses top-level network dependency JSON files and schedules them onto
CPU_P (performant) and CPU_E (efficient) cores.
"""

from __future__ import annotations

import sys
import os
import json
import argparse
import functools
import time as _time_mod
_PROC_T0 = _time_mod.time()
os.environ.setdefault("XPURT_SOLVE_T0", repr(_PROC_T0))
import numpy as np

# Add the in-tree xpu-rt directory to sys.path BEFORE site-packages so
# our local edits take priority over any shadowed install in the
# active conda env (xpurt has greedy_scheduler.py installed as a flat
# site-packages module — without insert(0, ...), the install shadows
# our updates).
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _REPO_ROOT)
sys.path.insert(0, os.path.join(_REPO_ROOT, "xpu-rt"))

from workload import Workload, Operation
from workload_factory import (
    create_workload_from_network_hierarchy,
    build_machine_combinations,
    build_handoff_transfer_times,
    expand_combinations_with_impls,
    machine_type_prefix,
    topo_tag_for_combination,
)
# `scheduler` pulls in cvxpy/mosek; defer that import so `--solver greedy`
# can run in environments where the MILP solver isn't installable (e.g. an
# xpurt env where numpy is pinned <2 for compatibility with another
# downstream consumer, but cvxpy expects numpy>=2).
from greedy_scheduler import (
    greedy_schedule,
    greedy_periodic_schedule,
    greedy_reserved_schedule,
    decomposed_schedule,
)
# Search-based pickers (HEFT + metaheuristics) and the CP-SAT backend. These
# share `schedule_decoder`'s SGS rather than the greedy placement loop.
from metaheuristics import (heft_schedule, heft_edf_schedule,
                            pso_schedule, sa_schedule)
from profile_loader import load_profiled_processing_times
from sender_delay import apply_sender_delay
from postprocessing import trim_periodic_after_nonperiodic_makespan, output_scheduled_json
from granularity_advisor import analyze_granularity, from_workload
import plot
import util_cap
import power_budget

# Path of the schedule JSON the last schedule_iree_networks call wrote (the utilisation cap reads it back).
LAST_OUTPUT_PATH = None

# Hardware constants — SpacemiT x60
CPU_P = "CPU_P"
CPU_E = "CPU_E"


def _parse_profile_targets(profile_cfg: dict, machine_core_counts: dict) -> dict | None:
    """Read the optional per-kind `hardware.profile.targets` (K3).

      "targets": {"cpu_p": "spacemit_x100", "cpu_e": "spacemit_a100"}

    Says which profile target each machine kind's measurements are filed
    under, for chips whose kinds are profiled as different targets (K3: X100
    and A100, via ModelBlaster's PROFILE_CPU). Each combination's hw label
    becomes `<hw>@<target>` (profile_loader.split_hw_label), so the two kinds'
    profiles are separate keys even when a profile folder name is shared.
    Topo tags are unchanged: ModelBlaster's K3 runner files multi-core
    profiles under topo_0..n-1 whatever the physical cpus (MB_TOPO_RELATIVE).
    Returns {KIND: target}, or None when absent (every K1 config).
    """
    raw = profile_cfg.get("targets")
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise ValueError(f"hardware.profile.targets: want {{kind: target}}, got {raw!r}")
    per_kind = {str(k).strip().upper(): v for k, v in raw.items()}
    kinds = set(machine_core_counts)
    missing = kinds - set(per_kind)
    unknown = set(per_kind) - kinds - {CPU_P, CPU_E}   # a 0-count kind may stay listed
    if missing or unknown:
        raise ValueError(f"hardware.profile.targets: kinds {sorted(per_kind)} vs "
                         f"hardware.machines {sorted(kinds)} (missing {sorted(missing)}, "
                         f"unknown {sorted(unknown)})")
    for kind in sorted(kinds):
        t = per_kind[kind]
        # used as a path component and split on '@'
        if not (isinstance(t, str) and t and not any(c in t for c in "@/")):
            raise ValueError(f"hardware.profile.targets.{kind.lower()}: want a target "
                             f"name, got {t!r}")
    return {kind: per_kind[kind] for kind in kinds}


def load_networks_config(json_path: str) -> tuple[dict, dict]:
    """
    Load a network dependencies JSON file and extract hardware/scheduler config.

    Reads from:
      - hardware.machines, hardware.profile_hw, hardware.profile, hardware.p_core_speedup
      - scheduler.*

    Returns:
      (networks_data, config) where networks_data is the full parsed JSON
      and config is a flat dict of resolved settings with defaults.
    """
    with open(json_path, 'r') as f:
        networks_data = json.load(f)

    hw = networks_data.get("hardware", {})
    sched = networks_data.get("scheduler", {})
    profile_cfg = hw.get("profile", {})
    profile_hw = hw.get("profile_hw", {})

    raw_seed = sched.get("random_seed", 0)
    seed = None if (isinstance(raw_seed, int) and raw_seed < 0) else int(raw_seed)

    # Parse hardware.machines into {machine_type: core_count}
    machines_cfg = hw.get("machines", {})
    if isinstance(machines_cfg, dict) and machines_cfg and all(isinstance(v, int) for v in machines_cfg.values()):
        machine_core_counts = {k.strip().upper(): v for k, v in machines_cfg.items() if v > 0}
        if not machine_core_counts:
            machine_core_counts = {CPU_P: 1, CPU_E: 1}
    else:
        machine_core_counts = {CPU_P: 1, CPU_E: 1}
    # hardware.serial_devices: machine kinds that are ONE physical device whose work never overlaps (VENTUNO Q: the
    # v75 NPU, kind htp). Each machine of a kind is planned as an independent parallel resource, so a serial device
    # must be one machine; N machines would plan N networks in parallel on one NPU (forest_dog finding, 2026-12-01).
    for k in hw.get("serial_devices", []) or []:
        n = machine_core_counts.get(str(k).strip().upper(), 0)
        if n > 1:
            raise SystemExit(f"hardware.serial_devices: {k} is one serial device, but hardware.machines.{k} = {n} "
                             f"(the scheduler would overlap its work); use {k}: 1")

    # Generalised profile_hw map: every key in `hardware.machines` may have
    # a corresponding entry in `hardware.profile_hw` mapping it to a
    # bitstream/backend tag (e.g. "HTP", "GPU_fp16", "RVV"). The legacy
    # cpu_p/cpu_e fields below are kept for back-compat with two-machine
    # configs and for profile_loader's "p"/"e" output bucketing — when more
    # than two kinds are present, the first key is the "p" bucket and the
    # rest fall into "e".
    profile_hw_map = {k.strip().lower(): v
                      for k, v in profile_hw.items()
                      if isinstance(v, str)}
    cfg = {
        "profile_hw_map":   profile_hw_map,
        # Per-dispatch implementations: {machine kind: {impl: profile hw}},
        # e.g. {"cpu_e": {"ime": "ime_k3_a100", "rvv": "rvv_k3_a100"}}. Used
        # only when scheduler.enable_impls is true.
        "impls": {k.strip().lower(): dict(v) for k, v in (hw.get("impls") or {}).items()
                  if isinstance(v, dict) and v},
        "enable_impls": bool(sched.get("enable_impls", False)),
        # Hold the solver to ModelBlaster's codegen contract (cores/
        # codegen_contract.json). None = on in shard mode, off otherwise.
        "codegen_contract": sched.get("codegen_contract", None),
        # Width margin (with the codegen contract): a wider core group is
        # offered only if >= this fraction faster than the next narrower one
        # kept (codegen_contract.margin_widths). 0 = off (exact ties only).
        "width_margin": float(sched.get("width_margin", 0.0)),
        "cpu_p_profile_hw": profile_hw.get("cpu_p", "RVV"),
        "cpu_e_profile_hw": profile_hw.get("cpu_e", "scalar"),
        "profile_target": profile_cfg.get("target", "spacemit_x60"),
        "profile_topo_tag": profile_cfg.get("topo_tag", "topo_0_1_2_3"),
        # When True, the profile_topo_tag above forces every machine
        # combination to look up profile data under that single topo,
        # regardless of combination size. Use this when the registry
        # models a multi-hart cluster as a single machine: the scheduler
        # sees 1 unit per kind, but the dispatched ops use the multi-core
        # measurements that match the cluster's actual width.
        "profile_topo_tag_override": bool(profile_cfg.get("topo_tag_override", False)),
        # Optional per-hw topo override, e.g.
        #   "topo_tag_per_hw": { "RVV": "topo_0", "scalar": "topo_0_1_2_3" }
        # Use this when one cluster maps to a single-hart machine
        # (singleton) and another cluster maps to a multi-hart unit —
        # each kind's machine model is one "slot" but profile lookups
        # need to read different topos to reflect the actual cluster
        # widths. Takes precedence over the scalar topo_tag_override.
        "profile_topo_tag_per_hw": profile_cfg.get("topo_tag_per_hw") or None,
        # Optional per-kind profile targets (K3: X100 and A100 profiled as
        # spacemit_x100 / spacemit_a100). Absent on every K1 config, which
        # then behaves exactly as before. See _parse_profile_targets.
        "profile_targets": _parse_profile_targets(profile_cfg, machine_core_counts),
        "gen_root": profile_cfg.get("gen_root", None),
        "p_core_speedup": float(hw.get("p_core_speedup", 1.5)),
        "random_seed": seed,
        "solver_verbosity": int(sched.get("solver_verbosity", 0)),
        # 20 s is the historical default. It lives here rather than on the
        # CLI flag so that a `scheduler.time_limit` in the workload spec can
        # actually take effect: an argparse default is not None, so it used to
        # win the `if time_limit is not None` override below every single run
        # and every spec's own value was dead.
        "time_limit": sched.get("time_limit", 20),
        # Which cvxpy backend the `milp` solver hands the model to.
        "cvxpy_solver": str(sched.get("cvxpy_solver", "MOSEK")),
        # Optional: run this solver first and start every other solver's
        # periodic-instance refinement from the counts it converged on.
        "seed_solver": sched.get("seed_solver") or None,
        # CP-SAT gets its own budget. It used to borrow the MILP's
        # `time_limit`, so `--solver cpsat` silently ran on the MILP's 20 s
        # fallback while the flag controlling it was documented "milp only".
        "cpsat_time_limit": float(sched.get("cpsat_time_limit", 300.0)),
        "use_profiled": bool(sched.get("use_profiled", False)),
        "prune_periodic": bool(sched.get("prune_periodic", True)),
        "restrict_makespan_to_nonperiodic": bool(sched.get("restrict_makespan_to_nonperiodic", True)),
        # greedy_reserved only: how much slower than its own fastest lane a
        # periodic op may run to stay off a lane the non-periodic jobs need.
        # None = the tuned default in greedy_scheduler.
        "reserved_max_slowdown": (float(sched["reserved_max_slowdown"])
                                  if sched.get("reserved_max_slowdown") is not None
                                  else None),
        # Which core groups a dispatch may run on: "prefix" (default),
        # "singletons" or "shard"; see workload_factory.build_machine_combinations.
        "machine_combination_mode": str(sched.get("machine_combination_mode", "prefix")),
        # Shard mode: the machine kinds that get multi-core blocks (others get
        # singletons only); None = all. XPURT_SHARD_KINDS=CPU_E,... overrides.
        "shard_kinds": ([str(k).strip().upper() for k in sched["shard_kinds"]]
                        if sched.get("shard_kinds") is not None else None),
        "enforce_same_processor_combinations": bool(sched.get("enforce_same_processor_combinations", True)),
        "machine_core_counts": machine_core_counts,
        # vq-integ2: hardware.combined_devices: extra core groups that span machine kinds, e.g.
        # [["GPU#0", "CPU_P#0", "CPU_P#1", "CPU_P#2", "CPU_P#3"]] = one dispatch holding the GPU and four A78C at once
        # (the VENTUNO gmpc CPU+GPU split). Timed from the first machine's kind profile at the group's width (topo tag of
        # its length); the overlap test serialises it against every group sharing one of its machines.
        "combined_devices": [[str(m).strip().upper() for m in g] for g in (hw.get("combined_devices") or [])],
        # Optional hand-off (worker wake-up) cost in ms between two different
        # cores, {from kind: {to kind: ms}}; fills the transfer table. Absent
        # = all zeros. See workload_factory.build_handoff_transfer_times.
        "handoff_ms": sched.get("handoff_ms") or None,
        # Optional sender's delay in ms, {core kind: ms}: a worker that wakes
        # another core's thread starts its own next layer that much later.
        # Absent = not applied. See sender_delay.apply_sender_delay.
        "sender_ms": sched.get("sender_ms") or None,
        # Optional price of core time in the decoder family's placement rule:
        # a number or "auto". Absent = earliest finish, the behaviour before it
        # existed. See docs/handoff_and_width_pricing.md.
        "core_time_price": sched.get("core_time_price"),
    }

    return networks_data, cfg


def pin_periodic_networks(workload, periodic_net_ids, verbose=True):
    """XPURT_HINT_PINNED: choose one core per periodic network for a pinned hint.

    Each periodic network goes, whole, to the single-machine combination that the
    non-periodic work wants least (`greedy_scheduler._nonperiodic_lane_demand`,
    summed per machine), among the machines where its per-instance chain still
    fits its window and its utilisation fits beside the periodic networks already
    placed there (heaviest network first). That is the micro-ROS placement rule
    stated as a hint: periodic work stays off the lanes the makespan needs.

    Returns {op_index: allowed_combination_index} for the windowed ops of every
    network that found a core; a network with no feasible core is left free.
    """
    import re
    from greedy_scheduler import _nonperiodic_lane_demand
    combos = workload.get_machine_combinations()
    machines = list(workload.machines)
    single = {c[0]: ci for ci, c in enumerate(combos) if len(c) == 1}
    demand_c = _nonperiodic_lane_demand(workload, combos)
    demand_m = {m: 0.0 for m in machines}
    for ci, c in enumerate(combos):
        for m in c:
            demand_m[m] = demand_m.get(m, 0.0) + demand_c[ci]
    # windowed ops per periodic network, grouped by instance (job)
    pat = {nid: re.compile(re.escape(nid) + r"\d+$") for nid in periodic_net_ids}
    by_net: dict = {}
    for i, op in enumerate(workload.operations):
        if op.max_end_t is None:
            continue
        jn = workload.job_names[op.job_id] if op.job_id is not None and op.job_id < len(workload.job_names) else ""
        nid = next((n for n, r in pat.items() if isinstance(jn, str) and r.match(jn)), None)
        if nid is None:
            continue
        by_net.setdefault(nid, {}).setdefault(op.job_id, []).append(i)
    util_m = {m: 0.0 for m in machines}
    stats = []
    for nid, jobs in by_net.items():
        period = None
        cost = {}
        for m, ci in single.items():
            # chain cost of one instance on this machine (sum: ops of one instance run serially on one core)
            tot, ok = 0.0, True
            first = next(iter(jobs.values()))
            for i in first:
                d = float(workload.operations[i].processing_times[ci])
                if not (d >= 0 and d < 1e5):
                    ok = False; break
                tot += d
            if ok:
                cost[m] = tot
        ops0 = workload.operations[next(iter(jobs.values()))[0]]
        win = float(ops0.max_end_t) - float(ops0.min_start_t or 0.0)
        stats.append((max(cost.values()) if cost else 0.0, nid, jobs, cost, win))
    pin = {}
    for _, nid, jobs, cost, win in sorted(stats, key=lambda x: -x[0]):
        # utilisation of this network on machine m = chain cost / window (window == period here)
        cands = [m for m in cost if cost[m] <= win + 1e-9 and util_m[m] + cost[m] / max(win, 1e-12) <= 1.0]
        if not cands:
            if verbose:
                print(f"  pinned hint: {nid} has no core that fits its window; left free", flush=True)
            continue
        m = min(cands, key=lambda m: (demand_m.get(m, 0.0), util_m[m], cost[m], m))
        util_m[m] += cost[m] / max(win, 1e-12)
        ci = single[m]
        for idxs in jobs.values():
            for i in idxs:
                pin[i] = ci
        if verbose:
            print(f"  pinned hint: {nid} ({len(jobs)} instances) -> {m} (non-periodic demand "
                  f"{demand_m.get(m, 0.0):.1f} ms, chain {cost[m]:.4f} ms / window {win:.4f} ms)", flush=True)
    return pin


def reserve_pinned_cores(workload, pin):
    """Extend a pin map (op -> allowed combination) so that no op outside it may use a
    combination containing a pinned core. Returned as {op: set(allowed combos)}; ops whose
    every option would be forbidden are left free."""
    combos = workload.get_machine_combinations()
    reserved = {m for ci in set(pin.values()) for m in combos[ci]}
    bad = {ci for ci, c in enumerate(combos) if any(m in reserved for m in c)}
    out = {i: {ci} for i, ci in pin.items()}
    for i, op in enumerate(workload.operations):
        if i in out:
            continue
        allowed = {ci for ci in range(len(combos)) if ci not in bad
                   and float(op.processing_times[ci]) < 1e5}
        if allowed and len(allowed) < len(combos):
            out[i] = allowed
    print(f"  pinned hint: reserved cores {sorted(reserved)} for the pinned networks "
          f"({sum(1 for i in out if i not in pin)} other ops restricted)", flush=True)
    return out


def run_pinned(workload, pin, picker):
    """Run `picker` with the windowed ops in `pin` restricted to their pinned
    combination (the others priced at 1e6 ms), restoring the workload after.
    The returned (t, alpha) is a valid schedule of the unpinned workload: it
    only uses combinations whose durations are unchanged."""
    saved = {}
    try:
        for i, ci in pin.items():
            op = workload.operations[i]
            saved[i] = op.processing_times
            allowed = ci if isinstance(ci, (set, frozenset)) else {ci}
            op.processing_times = [p if c in allowed else 1e6 for c, p in enumerate(saved[i])]
        return picker(workload)
    finally:
        for i, pt in saved.items():
            workload.operations[i].processing_times = pt

def schedule_iree_networks(
    networks_json_path: str = None,
    solver: str = "milp",
    solver_verbosity: int | None = None,
    time_limit: float | None = None,
    random_seed: int | None = None,
    p_core_speedup: float | None = None,
    use_profiled: bool | None = None,
    prune_periodic: bool | None = None,
    restrict_makespan_to_nonperiodic: bool | None = None,
    max_periodic_iters: int = 4,
    reserved_max_slowdown: float | None = None,
    cvxpy_solver: str | None = None,
    search_budget: float = 20.0,
    seed_solver: str | None = None,
    cpsat_time_limit: float | None = None,
    no_milp_native_warm_start: bool = False,
    duration_feedback: str | None = None,
    calibration: str | None = None,
    core_time_price=None,
    rank: str = "plan",
    rank_stress: float | None = None,
    candidates: str | None = None,
) -> tuple[Workload, np.ndarray, np.ndarray]:
    """
    Main function to schedule networks from a hierarchical network dependencies JSON file.
    CLI arguments override JSON config values when not None.

    `solver` selects the scheduling algorithm:
      - "milp"            (default) — global optimization via cvxpy/mosek
                              (`scheduler.schedule`).  One pass; no
                              periodic-instance refinement.
      - "greedy"            — list-scheduling heuristic via
                              `greedy_scheduler.greedy_schedule`. Runs
                              an iterative periodic-instance refinement
                              loop (start with num_instances=1 per
                              periodic network if
                              restrict_makespan_to_nonperiodic is set,
                              then grow only as actual contention pushes
                              the non-periodic makespan out — caps at
                              `max_periodic_iters`).
      - "greedy_reserved"   — `greedy_periodic`'s op ordering plus a
                              contention-aware combination choice for
                              periodic ops (least contended lane that
                              still meets the deadline, instead of the
                              fastest lane). See
                              `greedy_scheduler.greedy_reserved_schedule`.
      - "greedy_periodic"   — same loop as `greedy`, but the per-iter
                              picker prioritizes non-periodic ops over
                              periodic ones. Periodic ops only get
                              scheduled when no non-periodic is ready,
                              with an emergency-promote when delaying
                              would miss the periodic max_end_t
                              window. Use when the heterogeneous
                              workload has a non-periodic critical
                              path (e.g. yolov8) that vanilla greedy
                              fragments by interleaving periodic
                              instances (e.g. dronet 50ms).
    """
    _SOLVERS = ("milp", "milp_native", "greedy", "greedy_periodic",
                "greedy_reserved", "decomposed", "heft", "heft_edf", "pso",
                "sa", "cpsat", "agent", "agent+cpsat", "heur", "heur+cpsat", "auto", "periodic_pin")
    if solver not in _SOLVERS:
        raise ValueError(f"solver must be one of {_SOLVERS}, got {solver!r}")
    solver_used = solver
    script_dir = os.path.dirname(os.path.abspath(__file__))
    repo_base_path = os.path.abspath(os.path.join(script_dir, '..'))

    if networks_json_path is None:
        raise SystemExit("pass a workload spec (--networks-json data/toplevel/<spec>.json)")
    if not os.path.isabs(networks_json_path):
        networks_json_path = os.path.join(repo_base_path, networks_json_path)

    print("=" * 60)
    print("Loading network hierarchy from JSON...")
    print("=" * 60)
    print(f"\nLoading networks from: {networks_json_path}")

    networks_data, cfg = load_networks_config(networks_json_path)

    # CLI overrides (None = use JSON config value)
    cfg["p_core_speedup"] = p_core_speedup if p_core_speedup is not None else cfg["p_core_speedup"]
    cfg["random_seed"] = random_seed if random_seed is not None else cfg["random_seed"]
    cfg["solver_verbosity"] = solver_verbosity if solver_verbosity is not None else cfg["solver_verbosity"]
    cfg["time_limit"] = time_limit if time_limit is not None else cfg["time_limit"]
    cfg["use_profiled"] = use_profiled if use_profiled is not None else cfg["use_profiled"]
    cfg["prune_periodic"] = prune_periodic if prune_periodic is not None else cfg["prune_periodic"]
    cfg["restrict_makespan_to_nonperiodic"] = restrict_makespan_to_nonperiodic if restrict_makespan_to_nonperiodic is not None else cfg["restrict_makespan_to_nonperiodic"]
    cfg["reserved_max_slowdown"] = reserved_max_slowdown if reserved_max_slowdown is not None else cfg["reserved_max_slowdown"]
    cfg["cvxpy_solver"] = cvxpy_solver if cvxpy_solver is not None else cfg["cvxpy_solver"]
    cfg["seed_solver"] = seed_solver if seed_solver is not None else cfg["seed_solver"]
    cfg["cpsat_time_limit"] = (cpsat_time_limit if cpsat_time_limit is not None
                               else cfg["cpsat_time_limit"])

    machine_core_counts = cfg["machine_core_counts"]
    machine_combination_mode = cfg["machine_combination_mode"]
    shard_kinds = cfg.get("shard_kinds")
    if os.environ.get("XPURT_SHARD_KINDS"):
        shard_kinds = [k.strip().upper() for k in os.environ["XPURT_SHARD_KINDS"].split(",")
                       if k.strip()]
    # The spec may only name kinds this machine has (a gempair spec with
    # shard_kinds [CPU_E] has no CPU_E): keep the ones present.
    if shard_kinds is not None:
        shard_kinds = [k for k in shard_kinds if k in machine_core_counts]
    enforce_same_processor_combinations = cfg["enforce_same_processor_combinations"]
    cpu_p_profile_hw = cfg["cpu_p_profile_hw"]
    cpu_e_profile_hw = cfg["cpu_e_profile_hw"]
    profile_target = cfg["profile_target"]
    profile_topo_tag = cfg["profile_topo_tag"]
    profile_topo_tag_override = cfg["profile_topo_tag_override"]
    profile_topo_tag_per_hw = cfg["profile_topo_tag_per_hw"]
    profile_targets = cfg.get("profile_targets")   # None on K1 configs
    effective_p_core_speedup = cfg["p_core_speedup"]
    effective_random_seed = cfg["random_seed"]
    effective_solver_verbosity = cfg["solver_verbosity"]
    effective_time_limit = cfg["time_limit"]
    effective_use_profiled = cfg["use_profiled"]
    effective_prune_periodic = cfg["prune_periodic"]
    effective_restrict_makespan_to_nonperiodic = cfg["restrict_makespan_to_nonperiodic"]

    rng = np.random.default_rng(effective_random_seed)

    # Print network information
    networks = networks_data.get('networks', {})
    edges = networks_data.get('edges', [])
    print(f"\nFound {len(networks)} networks:")
    for network_id, network_info in networks.items():
        print(f"  - {network_id} (id: {network_info.get('id')}, identifier: {network_info.get('identifier')})")

    print(f"\nFound {len(edges)} network-level dependencies:")
    for edge in edges:
        print(f"  - {edge.get('from')} → {edge.get('to')}")

    print("\nResolved runtime configuration:")
    print(f"  Machine core counts: {machine_core_counts}")
    print(f"  Profile HW mapping: {CPU_P}->{cpu_p_profile_hw}, {CPU_E}->{cpu_e_profile_hw}")
    print(f"  Profile target/topology: target={profile_target}, topo_tag={profile_topo_tag}")
    if profile_targets is not None:
        print(f"  Per-kind profile targets: {profile_targets}")
    print(f"  p_core_speedup: {effective_p_core_speedup}")
    print(f"  random_seed: {'nondeterministic' if effective_random_seed is None else effective_random_seed}")
    print(f"  solver_verbosity: {effective_solver_verbosity}")
    print(f"  time_limit: {effective_time_limit}")
    print(f"  use_profiled: {effective_use_profiled}")
    print(f"  prune_periodic: {effective_prune_periodic}")
    print(f"  restrict_makespan_to_nonperiodic: {effective_restrict_makespan_to_nonperiodic}")
    print(f"  cvxpy_solver (milp only): {cfg['cvxpy_solver']}")
    print(f"  machine_combination_mode: {machine_combination_mode}")
    if machine_combination_mode == "shard":
        print(f"  shard_kinds: {'all' if shard_kinds is None else shard_kinds}")
    print(f"  enforce_same_processor_combinations: {enforce_same_processor_combinations}")

    # Boards with a capability table (K1, K3): refuse a backend a core kind
    # cannot execute (e.g. an IME build on a cluster without IME) before
    # solving, for the main profile_hw map and every implementation.
    import capabilities as _capabilities
    if profile_target in _capabilities.CAPABILITIES_BY_TARGET:
        _caps = _capabilities.capabilities_for_target(profile_target)
        _capabilities.check_profile_hw_map(cfg["profile_hw_map"], capabilities=_caps)
        for _kind, _impl_hw in cfg["impls"].items():
            for _hw in _impl_hw.values():
                _capabilities.check_profile_hw_map({_kind: _hw}, capabilities=_caps)

    # Build machines list and the core groups (topologies) a dispatch may use
    machines, machine_combinations = build_machine_combinations(
        machine_core_counts, mode=machine_combination_mode, shard_kinds=shard_kinds)
    for _grp in cfg.get("combined_devices") or []:       # vq-integ2: cross-kind groups (hardware.combined_devices)
        _bad = [m for m in _grp if m not in machines]
        if _bad or len(set(_grp)) != len(_grp) or len(_grp) < 2:
            raise SystemExit(f"hardware.combined_devices: bad group {_grp} (machines {machines})")
        if _grp not in machine_combinations:
            machine_combinations.append(list(_grp))
            print(f"  combined device: {'+'.join(_grp)} (timed as {machine_type_prefix(_grp[0])} "
                  f"{topo_tag_for_combination(_grp)})")
    n_cores = len(machines)
    transfer_times = build_handoff_transfer_times(machines, cfg["handoff_ms"])
    if cfg["handoff_ms"]:
        print(f"  Hand-off cost between cores (ms, from kind -> to kind): {cfg['handoff_ms']}")
    # PRICE OF CORE TIME in the decoder family's placement rule: None, a
    # number, or "auto" (`scheduler.core_time_price`, or --core-time-price,
    # which wins).
    from metaheuristics import _parse_price_policy
    _price_policy = _parse_price_policy(
        core_time_price if core_time_price is not None else cfg.get("core_time_price"))
    if _price_policy is not None:
        print(f"  core_time_price: {_price_policy}")

    # Map each combination to its profile hw and topo tag.
    # The general path uses the full profile_hw_map (machine-kind → hw
    # backend), so configs with three or more machine kinds (e.g.
    # CPU/GPU/HTP) work the same way as the legacy CPU_P/CPU_E split.
    profile_hw_map = cfg["profile_hw_map"]
    combo_hw = []
    for combo in machine_combinations:
        core_type = machine_type_prefix(combo[0])
        hw = profile_hw_map.get(core_type.lower())
        if hw is None:
            # Fall back to the legacy two-machine convention.
            hw = cpu_p_profile_hw if core_type == CPU_P else cpu_e_profile_hw
        combo_hw.append(hw)

    # Per-dispatch implementations. `hardware_target` says which cores run a
    # dispatch; with several implementations on one core (e.g. an A100 core's
    # IME matrix unit and its vector unit) it cannot say which one. Offer each
    # core group of such a kind once per implementation, timed from that
    # implementation's profile, and record the solver's choice as the
    # dispatch's `impl`. Groups of kinds without implementations keep None.
    combo_impls: list[str | None] | None = None
    if cfg["enable_impls"]:
        if not cfg["impls"]:
            raise SystemExit("scheduler.enable_impls is true but hardware.impls "
                             "names no implementations")
        unknown = set(cfg["impls"]) - {k.lower() for k in machine_core_counts}
        if unknown:
            raise SystemExit(f"hardware.impls names machine kinds that hardware.machines "
                             f"does not have: {sorted(unknown)}")
        machine_combinations, combo_hw, combo_impls = expand_combinations_with_impls(
            machine_combinations, combo_hw, cfg["impls"])
        print(f"  Implementations: {cfg['impls']} -> {len(machine_combinations)} "
              f"(core group, impl) options")

    # Per-kind profile targets: 'ime_k3_a100@spacemit_a100' reads that folder
    # under that target (profile_loader.split_hw_label). Applied after the
    # impl expansion so every implementation of a kind reads its kind's target.
    if profile_targets is not None:
        combo_hw = [f"{hw}@{profile_targets[machine_type_prefix(c[0])]}"
                    for hw, c in zip(combo_hw, machine_combinations)]

    # Optional: build profiled processing times if requested
    processing_times: dict[str, list[float]] | None = None
    combined_profiled_p: dict[int, dict] | None = None
    combined_profiled_e: dict[int, dict] | None = None
    profiled_by_network: dict[str, dict[str, dict[int, dict]]] | None = None
    if effective_use_profiled:
        print("\nUsing profiled runtimes where available...")
        # Resolve which override flavor to pass: per-hw dict wins over
        # single-string override.
        if profile_topo_tag_per_hw:
            tt_override = dict(profile_topo_tag_per_hw)
        elif profile_topo_tag_override:
            tt_override = profile_topo_tag
        else:
            tt_override = None
        processing_times, combined_profiled_p, combined_profiled_e, profiled_by_network = load_profiled_processing_times(
            networks=networks,
            repo_base_path=repo_base_path,
            machine_combinations=machine_combinations,
            combo_hw=combo_hw,
            profile_target=profile_target,
            # The loader buckets a profile as "p" when its hw label equals this;
            # with per-kind targets that is CPU_P's label.
            cpu_p_profile_hw=(cpu_p_profile_hw if profile_targets is None else
                              f"{profile_hw_map.get(CPU_P.lower(), cpu_p_profile_hw)}"
                              f"@{profile_targets[CPU_P]}"),
            cpu_e_profile_hw=cpu_e_profile_hw,
            rng=rng,
            p_core_speedup=effective_p_core_speedup,
            topo_tag_override=tt_override,
            gen_root=cfg["gen_root"],
        )
        if duration_feedback:
            # Scheduling feedback: profiled time * (measured / predicted) per
            # (network, dispatch, machine kind). See xpu-rt/duration_feedback.py.
            import duration_feedback as _dfb
            _doc = _dfb.load(duration_feedback)
            _kinds = [machine_type_prefix(c[0]).lower() for c in machine_combinations]
            _st = _dfb.apply(processing_times, networks.keys(), _kinds, _doc)
            print(f"  duration feedback: {duration_feedback} "
                  f"(rounds {_doc.get('rounds', [])}): scaled {_st['ops_scaled']} op(s), "
                  f"{_st['values_scaled']} value(s); factors {_dfb.summarize(_doc)}")
        if calibration:
            # Calibrated feedback: robust per-op costs, dispatch gap, and harts
            # reserved for networks that were blocked. See xpu-rt/calibration_feedback.py.
            import calibration_feedback as _cfb
            _cdoc = _cfb.load(calibration)
            _kinds = [machine_type_prefix(c[0]).lower() for c in machine_combinations]
            _st = _cfb.apply(processing_times, networks.keys(), machine_combinations, _kinds, _cdoc)
            print(f"  calibration: {calibration} (rounds {_cdoc.get('rounds', [])}): {_st}; "
                  f"reserved {_cdoc.get('reserve', {})}")
    elif duration_feedback or calibration:
        raise SystemExit("--duration-feedback/--calibration need profiled runtimes (use_profiled)")

    # "Periodic" means the op belongs to a network the workload declared
    # with a `period`.  Not "the op has a time window": a sporadic network
    # carries min_start_t/max_end_t too, so the window test folds yolov8
    # into the periodic set and reports a workload built around it as
    # having no non-periodic work at all.
    periodic_net_ids = {nid for nid, info in networks.items()
                        if info.get("period") is not None}

    def _is_periodic_op(workload, op) -> bool:
        # `job_names` is indexed by job_id, not by operation index. Indexing
        # it with the op index (as this did) made the "non-periodic only"
        # makespan silently equal the all-operations makespan, because every
        # op past the job count read as "" and so counted as non-periodic.
        # The refinement loop below then sized each periodic network from a
        # makespan that its own instances had inflated — a feedback loop that
        # grew instance counts every pass until it hit --max-periodic-iters
        # (e.g. 34 -> 50 -> 70 -> 90 ms on the QRB5165 3-way workload)
        # instead of converging.
        job_id = getattr(op, "job_id", None)
        if job_id is None or job_id >= len(workload.job_names):
            return False
        jn = workload.job_names[job_id]
        if not isinstance(jn, str):
            return False
        return any(jn.startswith(nid) and jn[len(nid):].isdigit() and jn != nid
                   for nid in periodic_net_ids)

    # ModelBlaster's codegen contract: a convolution's weights are packed for
    # its core width, so every instance of one must take one width, and that
    # width must divide its output channels. On by default in shard mode, the
    # mode that offers several widths per dispatch.
    contract = None
    use_contract = cfg["codegen_contract"]
    if use_contract is None:
        use_contract = machine_combination_mode == "shard"
    # XPURT_UNIFORM_PACKED_WIDTH=1/0 overrides the spec (used by board scripts).
    if os.environ.get("XPURT_UNIFORM_PACKED_WIDTH") in ("0", "1"):
        use_contract = os.environ["XPURT_UNIFORM_PACKED_WIDTH"] == "1"
    # XPURT_SHARD_ONLY_NETS=net1,net2: only these networks may take more than
    # one core per dispatch; every other network stays on single cores.
    shard_only = {n.strip() for n in os.environ.get("XPURT_SHARD_ONLY_NETS", "").split(",")
                  if n.strip()}
    if use_contract:
        import codegen_contract
        if not profiled_by_network:
            print("  codegen contract: skipped, it needs profiled module names "
                  "(use_profiled)")
        else:
            contract = codegen_contract.load()
            print(f"  codegen contract: {codegen_contract.contract_path()}")
    _net_ids = sorted(profiled_by_network or {}, key=len, reverse=True)
    from codegen_contract import PRICED_OUT_MS as codegen_contract_priced_out_ms
    # hw-suite H9p-h, opt-in: XPURT_NET_KIND_FILTER="<net>:<kind>[/<widths>][;...]" keeps only those
    # options (core kind, width) for that network's dispatches (xpu-rt/net_kind_filter.py). Unset: unchanged.
    import net_kind_filter as _nkf
    _kind_filter = _nkf.from_env()
    _kind_filter_stats: dict = {}

    # Which profile's module name the contract reads for an op. The contract
    # only restricts multi-core options, so it must see the backend of the
    # kind that HAS them: with shard_kinds, that kind's bucket goes first
    # (FireSim A28: shard_kinds [CPU_E] reads the V256D128_rvv name, not the
    # Gemmini one that "p" would give on a config with both kinds).
    _wide = {machine_type_prefix(c[0]) for c in machine_combinations if len(c) > 1}
    _bucket_order = (("e", "p") if _wide and _wide <= {CPU_E} else ("p", "e"))

    def _module_name_of(op):
        name = str(op.operation_name or "")
        for net in _net_ids:
            rest = name[len(net):] if name.startswith(net) else None
            if rest is None or not (rest.startswith("_") or rest[:1].isdigit()):
                continue
            for bucket in _bucket_order:
                rec = profiled_by_network[net].get(bucket, {}).get(op.operation_id)
                if rec and rec.get("module_name"):
                    return rec["module_name"], net
            return None, net
        return None, None

    def _build_workload():
        workload = _create_workload()
        if shard_only:
            combos = workload.get_machine_combinations()
            wide = [k for k, c in enumerate(combos) if len(c) > 1]
            n_ops = 0
            for op in workload.operations:
                net = next((n for n in sorted(networks, key=len, reverse=True)
                            if str(op.operation_name or "").startswith(n)), None)
                if net is not None and net not in shard_only:
                    op.processing_times = list(op.processing_times)
                    for k in wide:
                        if k < len(op.processing_times):
                            op.processing_times[k] = codegen_contract_priced_out_ms
                    n_ops += 1
            print(f"  XPURT_SHARD_ONLY_NETS={sorted(shard_only)}: {n_ops} op(s) of "
                  f"other networks limited to single cores")
        # PREDECLARE A30 (vsros_sweep K1, XPU-RT over vendor EP): a network may name the core groups it can run on
        # (networks.<net>.allowed_groups = [[machine, ...], ...]); every other group is priced out with the same
        # PRICED_OUT value as XPURT_SHARD_ONLY_NETS. Used where the runtime's own threads are pinned (the K1 SpaceMIT
        # EP keeps one pool on harts 0-3, so its jobs may only take cluster-0 prefix blocks). Absent = unchanged.
        _allowed = {n: {tuple(g) for g in v["allowed_groups"]} for n, v in networks.items() if v.get("allowed_groups")}
        if _allowed:
            combos = workload.get_machine_combinations()
            n_ops = n_opt = 0
            for op in workload.operations:
                net = next((n for n in sorted(networks, key=len, reverse=True)
                            if str(op.operation_name or "").startswith(n)), None)
                if net not in _allowed:
                    continue
                op.processing_times = list(op.processing_times)
                for k, c in enumerate(combos):
                    if tuple(c) not in _allowed[net] and k < len(op.processing_times):
                        op.processing_times[k] = codegen_contract_priced_out_ms; n_opt += 1
                n_ops += 1
            print(f"  allowed_groups: {n_ops} op(s) of {sorted(_allowed)} limited; {n_opt} option(s) priced out")
        if _kind_filter is not None:
            _kind_filter_stats.clear()
            _kind_filter_stats.update(_nkf.apply(workload, networks, _kind_filter,
                                                 codegen_contract_priced_out_ms))
            print(f"  {_nkf.ENV}: {json.dumps(_kind_filter_stats)}")
        if contract is not None:
            st = codegen_contract.apply_to_workload(workload, _module_name_of, contract,
                                                    margin=cfg["width_margin"])
            print(f"  codegen contract: pinned {st['pinned_dispatches']} packed-weight "
                  f"dispatch(es) to one width, excluded {st['oc_excluded_options']} "
                  f"option(s) whose width does not divide OC"
                  + (f"; no common width for {st['unpinnable'][:4]}" if st["unpinnable"] else ""))
            print(f"  codegen contract: {st['unshareable_options']} multi-core option(s) of "
                  f"ops without a pool path excluded; width margin {cfg['width_margin']:.0%}: "
                  f"{st['margin_excluded_options']} option(s) excluded, "
                  f"{st['margin_narrowed_dispatches']} dispatch(es) given a narrower width")
        if _kind_filter is not None:
            _no_opt = _nkf.check_usable(workload, networks, _kind_filter, codegen_contract_priced_out_ms)
            if _no_opt:
                raise SystemExit(f"{_nkf.ENV}: {len(_no_opt)} dispatch(es) have no usable option left "
                                 f"after the filter and the codegen contract, e.g. {_no_opt[:4]}")
        if _price_policy is not None:
            # Read by schedule_decoder.DecoderContext; the greedy pickers,
            # CP-SAT and the MILP do not look at it.
            workload.core_time_price = _price_policy
        # Network names for job -> (network, instance) splits (job_names.split_job_name); read by the
        # memctn adapter (memctn_sched), where a trailing-digit split would merge det0..det7 into one network.
        workload.network_names = sorted({str(v.get("identifier", k)) for k, v in networks.items()})
        _opf = os.environ.get("XPURT_OP_FACTORS")
        if _opf:
            # hw-suite H12a (xf2c, opt-in): per-operation duration factors by machine kind,
            # {"<operation_name>": {"cpu_p": f, "cpu_e": f}} (operation_name = "<job><dispatch>",
            # e.g. "det00_dispatch_1"). Each factor multiplies that op's profiled times on every
            # combination of that kind; priced-out options (>= 1e5 ms) and ops not in the file
            # are unchanged. Periodic instances share one times list, so each scaled op gets a copy.
            _F = json.load(open(_opf))
            _ck = [machine_type_prefix(c[0]).lower() for c in workload.get_machine_combinations()]
            _n_ops = _n_vals = 0
            for _op in workload.operations:
                _f = _F.get(str(_op.operation_name or ""))
                if not _f:
                    continue
                _pt = list(_op.processing_times)
                for _c, _t in enumerate(_pt):
                    if _c < len(_ck) and _t is not None and np.isfinite(_t) and float(_t) < 1e5 and _ck[_c] in _f:
                        _pt[_c] = float(_t) * float(_f[_ck[_c]]); _n_vals += 1
                _op.processing_times = _pt
                _n_ops += 1
            print(f"  XPURT_OP_FACTORS={_opf}: scaled {_n_ops} op(s), {_n_vals} value(s)")
        return workload

    def _create_workload():
        return create_workload_from_network_hierarchy(
            networks_data=networks_data,
            repo_base_path=repo_base_path,
            machines=machines,
            transfer_times=transfer_times,
            p_core_speedup=effective_p_core_speedup,
            random_seed=effective_random_seed,
            processing_times=processing_times,
            machine_combinations=machine_combinations,
        )

    _price_solvers = ("heft", "heft_edf", "pso", "sa")
    _won_price_result = None
    if _price_policy is not None and solver != "auto" and solver not in _price_solvers:
        print(f"  NOTE: core_time_price={_price_policy} is set, but solver "
              f"'{solver}' does not implement it (only {', '.join(_price_solvers)} "
              f"do); it has no effect on this solve.")

    if solver == "milp":
        # Single global solve. Build workload once, run the MILP
        # scheduler, post-process trim.
        print(f"\nCreating workload from network hierarchy...")
        combined_workload = _build_workload()

        print(f"\nWorkload created successfully!")
        print(f"  Total operations: {len(combined_workload.operations)}")
        print(f"  Scheduler machines ({len(combined_workload.machines)} cores): {combined_workload.machines}")
        print(
            f"  Machine combination options: {len(combined_workload.get_machine_combinations())} "
            f"(mode={machine_combination_mode})"
        )
        print(f"  Job names: {combined_workload.job_names}")

        operations_with_multiple_predecessors = [
            op for op in combined_workload.operations if len(op.predecessors) > 1
        ]
        print(f"  Operations with multiple predecessors: {len(operations_with_multiple_predecessors)}")
        independent_jobs = sum(1 for op in combined_workload.operations if not op.predecessors)
        print(f"  Independent jobs (can run in parallel): {independent_jobs}")

        print("\n" + "=" * 60)
        print("Scheduling combined workload (MILP)...")
        print("=" * 60)
        from scheduler import schedule as milp_schedule
        result = milp_schedule(
            combined_workload,
            solver_verbosity=effective_solver_verbosity,
            time_limit=effective_time_limit,
            restrict_makespan_to_nonperiodic=effective_restrict_makespan_to_nonperiodic,
            prune_cross_period_constraints=effective_prune_periodic,
            cvxpy_solver=cfg["cvxpy_solver"],
        )
        t, alpha, _, _ = result

        if effective_prune_periodic:
            combined_workload, t, alpha = trim_periodic_after_nonperiodic_makespan(
                combined_workload, t, alpha,
                horizon_ms=networks_data.get("horizon_ms"),
            )
    else:
        # Every non-MILP solver: iterative periodic-instance refinement.
        # See greedy_scheduler for the per-pass algorithm; only the picker
        # discipline differs between them.
        # Loop strategy:
        #   - low-seed: force num_instances=1 per periodic network when
        #     restrict_makespan_to_nonperiodic is set (otherwise the
        #     workload_factory horizon S_np/(1-F_p) inflates the seed
        #     and the joint schedule converges to a bad equilibrium —
        #     non-periodic finishes late *because of* over-allocated
        #     periodic, justifying the over-allocation).
        #   - per pass: build workload, run greedy, measure makespan
        #     over non-periodic ops only (when the flag is set), grow
        #     periodic counts to ceil(makespan/period) for any short
        #     network; iterate until counts are stable or
        #     `max_periodic_iters` is hit.
        # `auto` runs every fast heuristic and keeps the best result. Each
        # pass costs a second or two even on the largest workloads here, and
        # no single picker discipline wins everywhere: `greedy_reserved`
        # matches the MILP optimum on the QRB5165 3-way workload (33.57 ms
        # against 90.13 for every other picker), while plain `greedy` is the
        # only one that lands every dronet window on QRB5165 dronet@5ms +
        # yolov8n, and `decomposed` is the only one that does so on the
        # FireSim dronet@50ms + yolov8. Trying all of them and scoring the
        # results removes that per-workload guess.
        #
        # `greedy_reserved` earns nothing on the 48 specs that build from the
        # rose-infra data root: it is the unique best candidate on 0 of them,
        # and dropping it from this list changes `auto`'s answer on 0 of them.
        # It stays because the workload its case rests on — the QRB5165 3-way,
        # where it matches the MILP optimum — is one of the specs that root
        # cannot build, and a pass costs about a second. See §4.6 of
        # docs/scheduler_solver_study.md, which names the measurement that
        # would justify removing it.
        if solver == "auto" and _price_policy is not None:
            # The greedy pickers choose op and combination together by earliest
            # completion and have no place for a core-time price, so a
            # candidate from them would be ranked against priced ones on
            # makespan alone. With a price set, `auto` only runs the solvers
            # that implement it.
            candidate_solvers = ["heft", "heft_edf"]
            print(f"auto: core_time_price={_price_policy} is set; candidates "
                  f"restricted to the solvers that implement it: "
                  f"{', '.join(candidate_solvers)} (greedy_reserved, "
                  f"greedy_periodic, greedy and decomposed do not)")
        elif solver == "auto" and candidates:
            # An explicit portfolio (--candidates). "cpsat:warmbest" / "cpsat:cold" pick the CP-SAT warm start
            # for that candidate only (XPURT_CPSAT_WARM otherwise).
            candidate_solvers = [c.strip() for c in candidates.split(",") if c.strip()]
            _bad = [c for c in candidate_solvers if c.split(":")[0] not in _SOLVERS or c.split(":")[0] == "auto"]
            if _bad:
                raise ValueError(f"--candidates: unknown solver(s) {_bad}")
            print(f"auto: candidates {', '.join(candidate_solvers)}")
        elif solver == "auto":
            candidate_solvers = ["greedy_reserved", "greedy_periodic",
                                 "greedy", "decomposed", "heft", "heft_edf"]
        else:
            candidate_solvers = [solver]

        # `seed_solver` attacks the refinement loop's own failure mode. The
        # loop starts every periodic network at one instance and grows the
        # count from the makespan it measures; where the extra instances push
        # the makespan out faster than they cover it, that never reaches a
        # fixed point and the run ends on a schedule holding fewer instances
        # than its own makespan needs. Running a solver that *does* converge
        # first and starting the others from its counts skips the runaway.
        _seed_solver = cfg["seed_solver"]
        _seed_counts: dict[str, int] = {}
        # A seeding pass is not a candidate: `--solver greedy --seed-solver X`
        # must still return greedy's schedule, not X's. It only competes when
        # it was already in the candidate set (i.e. under `auto`).
        _seed_is_candidate = bool(_seed_solver) and _seed_solver in candidate_solvers
        if _seed_solver:
            candidate_solvers = ([_seed_solver]
                                 + [c for c in candidate_solvers if c != _seed_solver])

        # A workload that declares `num_instances` (gen_random_workload
        # emits one per periodic network, sized from the horizon it laid the
        # sporadic tasks into) gets exactly that count: the refinement loop
        # sizes counts for workloads that DON'T say, and a document that does
        # say has already decided. Two things went wrong when it did not:
        #   - overwriting the count with 1 and then growing from the
        #     *non-periodic* makespan meant a workload of nothing but
        #     periodic tasks measured a makespan of 0 and converged at one
        #     instance of each network — mlp_control ran once, at t=0, and
        #     never again;
        #   - growing past a declared count undoes the generator's
        #     --cap-instances and --max-ops budgets at schedule time, which
        #     is where the operation count actually costs something.
        # Read from the spec before the candidate loop below starts writing
        # counts back into it.
        declared_instances: dict[str, int] = {}
        for net_id, net_info in networks.items():
            if net_info.get("period") is None:
                continue
            declared = net_info.get("num_instances")
            if isinstance(declared, int) and not isinstance(declared, bool) and declared > 0:
                declared_instances[net_id] = declared

        # The workload's own span, when it states one: periodic instances
        # cover at least this much even if the non-periodic work finishes
        # earlier (or there is none at all).
        try:
            declared_horizon = max(0.0, float(networks_data.get("horizon_ms") or 0.0))
        except (TypeError, ValueError):
            declared_horizon = 0.0
        if declared_instances or declared_horizon:
            print(f"  Workload declares horizon {declared_horizon:.0f} ms and "
                  f"{len(declared_instances)} explicit periodic instance "
                  f"counts; those counts are used as given. Networks without "
                  f"one are still sized by the refinement loop below.")

        # The refinement loop below grows `num_instances` in place, so each
        # candidate has to start from the spec's own counts again.
        _seed_instances = {
            net_id: net_info.get("num_instances")
            for net_id, net_info in networks.items()
        }

        _candidate_results = []
        _candidate_price_result: dict = {}
        _candidate_handoff: dict = {}
        for candidate in candidate_solvers:
            for net_id, seeded in _seed_instances.items():
                if seeded is None:
                    networks_data["networks"][net_id].pop("num_instances", None)
                else:
                    networks_data["networks"][net_id]["num_instances"] = seeded

            if effective_restrict_makespan_to_nonperiodic:
                for net_id, net_info in networks.items():
                    if net_info.get("period") is None:
                        continue
                    if net_id in declared_instances:
                        continue      # the workload said; not the loop's call
                    networks_data["networks"][net_id]["num_instances"] = (
                        _seed_counts.get(net_id, 1))
            if _seed_counts and candidate != _seed_solver:
                print(f"  seeded from {_seed_solver}: "
                      + ", ".join(f"{k}×{v}" for k, v in _seed_counts.items()))

            # Pick the per-pass picker function.
            if candidate == "greedy_periodic":
                _greedy_fn = greedy_periodic_schedule
            elif candidate == "greedy_reserved":
                _greedy_fn = functools.partial(
                    greedy_reserved_schedule,
                    max_slowdown=cfg["reserved_max_slowdown"])
            elif candidate == "decomposed":
                _greedy_fn = decomposed_schedule
            elif candidate == "heft":
                _greedy_fn = heft_schedule
            elif candidate == "heft_edf":
                _greedy_fn = heft_edf_schedule
            elif candidate == "periodic_pin":
                # Opt-in: each periodic network pinned whole to one core, then the
                # aperiodic dispatches on the residual capacity (xpu-rt/periodic_pin.py).
                from periodic_pin import periodic_pin_schedule
                _greedy_fn = functools.partial(
                    periodic_pin_schedule, time_limit=cfg["cpsat_time_limit"],
                    restrict_to_nonperiodic=effective_restrict_makespan_to_nonperiodic)
            elif candidate == "pso":
                _greedy_fn = functools.partial(
                    pso_schedule, seed=effective_random_seed or 0,
                    time_budget=search_budget,
                    restrict_to_nonperiodic=effective_restrict_makespan_to_nonperiodic)
            elif candidate == "sa":
                _greedy_fn = functools.partial(
                    sa_schedule, seed=effective_random_seed or 0,
                    time_budget=search_budget,
                    restrict_to_nonperiodic=effective_restrict_makespan_to_nonperiodic)
            elif candidate == "milp_native":
                # Same MILP as `milp`, built straight against MOSEK's Optimizer
                # API. Worth a separate solver rather than a --cvxpy-solver
                # value because it does not go through cvxpy at all — which is
                # the point: cvxpy cannot pass a MIP start, and this can.
                # Warm-started from HEFT by default; cold it is ~2x worse and
                # still loses to the seed it would have been given.
                from mosek_native import schedule_mosek_native

                def _greedy_fn(_w, _tl=effective_time_limit or 120.0,
                               _warm=not no_milp_native_warm_start):
                    ws = heft_schedule(_w) if _warm else None
                    return schedule_mosek_native(
                        _w, time_limit=_tl, warm_start=ws,
                        restrict_to_nonperiodic=effective_restrict_makespan_to_nonperiodic,
                        verbose=effective_solver_verbosity > 0)
            elif candidate.split(":")[0] in ("cpsat", "agent+cpsat", "heur+cpsat"):
                from cpsat_scheduler import cpsat_schedule
                _cp = functools.partial(
                    cpsat_schedule, time_limit=cfg["cpsat_time_limit"],
                    restrict_to_nonperiodic=effective_restrict_makespan_to_nonperiodic,
                    verbose=True)
                # XPURT_CPSAT_WARM=heft|heft_edf: hint CP-SAT with that list schedule
                # (warm start). XPURT_CPSAT_WARM=best: "cpsat:warmbest" of the QRB5165
                # solver sweep (qnn_models/flow_c/sweeps/qrb5165_sched_algo_sweep10_*/
                # scripts/sweep10_runner.py): hint from the best of the six constructive
                # pickers, ranked feasible first, then makespan, then objective.
                # Unset = the cold solve, unchanged.
                _ws = os.environ.get("XPURT_CPSAT_WARM", "")
                if ":" in candidate:
                    _ws = {"warmbest": "best", "best": "best", "cold": "", "heft": "heft",
                           "heft_edf": "heft_edf"}.get(candidate.split(":", 1)[1], _ws)
                if _ws == "best":
                    from schedule_decoder import DecoderContext as _DC, evaluate as _ev

                    # XPURT_SOLVE_DEADLINE_S=<s> (opt-in; unset = unchanged): a wall budget for
                    # the whole warm-best solve, counted from process start, kept below the
                    # caller's external wall (e.g. `timeout 3600` -> 3300). The hint pickers
                    # run under a per-picker alarm for what is left of
                    # XPURT_CPSAT_HINT_SHARE (default 0.6) of the budget, the CP-SAT limit is
                    # cut to what remains minus XPURT_SOLVE_DEADLINE_MARGIN_S (default 120 s,
                    # for the payload build and the write-out), and if nothing remains CP-SAT
                    # is skipped and the hint is returned (needs XPURT_CPSAT_FALLBACK=hint).
                    # Without it, a 75k-op workload spends > 1 h in the O(n^2) pickers and the
                    # external wall kills the process before CP-SAT or the hint fallback runs.
                    _dl = float(os.environ.get("XPURT_SOLVE_DEADLINE_S", "0") or 0)
                    _dl_margin = float(os.environ.get("XPURT_SOLVE_DEADLINE_MARGIN_S", "120"))
                    _dl_share = float(os.environ.get("XPURT_CPSAT_HINT_SHARE", "0.6"))

                    def _elapsed():
                        import time as _t
                        try:
                            import psutil as _ps
                            return _t.time() - _ps.Process().create_time()
                        except Exception:
                            return _t.time() - _PROC_T0

                    class _PickerBudget(Exception):
                        pass

                    def _best(w):
                        import signal as _sig
                        c = _DC(w); cands = []
                        _pk = (greedy_schedule, greedy_periodic_schedule, greedy_reserved_schedule,
                               decomposed_schedule, heft_schedule, heft_edf_schedule)
                        # XPURT_HINT_PINNED=1 (opt-in; unset = unchanged): one more candidate set,
                        # each periodic network pinned whole to one core (pin_periodic_networks),
                        # then the pickers in XPURT_HINT_PINNED_PICKERS (default heft,heft_edf); run
                        # before the free pickers so a deadline cannot starve it.
                        if os.environ.get("XPURT_HINT_PINNED") == "1":
                            _pin = pin_periodic_networks(w, periodic_net_ids)
                            if _pin and os.environ.get("XPURT_HINT_PINNED_RESERVE") == "1":
                                # Reserve each pinned core for its periodic network: every other op is
                                # kept off the combinations that use it (micro-ROS's one-network-per-hart).
                                _pin = reserve_pinned_cores(w, _pin)
                            _pp = {"heft": heft_schedule, "heft_edf": heft_edf_schedule,
                                   "greedy_reserved": greedy_reserved_schedule,
                                   "greedy_periodic": greedy_periodic_schedule,
                                   "greedy": greedy_schedule, "decomposed": decomposed_schedule}
                            for _nm in os.environ.get("XPURT_HINT_PINNED_PICKERS", "heft,heft_edf").split(","):
                                _nm = _nm.strip()
                                if not _pin or _nm not in _pp:
                                    continue
                                _left = (_dl * _dl_share - _elapsed()) if _dl else None
                                if _left is not None and _left <= 1.0:
                                    print(f"  warm-best: hint budget spent, skipping pinned {_nm}", flush=True)
                                    continue
                                if _left is not None:
                                    def _ring(*_a):
                                        raise _PickerBudget()
                                    _sig.signal(_sig.SIGALRM, _ring); _sig.alarm(max(1, int(_left)))
                                try:
                                    t_, al_ = run_pinned(w, _pin, _pp[_nm])
                                    o, ms, _ = _ev(c, t_, al_, True)
                                    cands.append(((1 if ms > 0 else 0, ms, o), (t_, al_), f"pinned:{_nm}"))
                                    print(f"  warm-best: pinned {_nm} objective={o:.4f} misses={ms} "
                                          f"(elapsed {_elapsed():.0f} s)", flush=True)
                                except _PickerBudget:
                                    print(f"  warm-best: pinned {_nm} stopped at the hint budget", flush=True)
                                except Exception as _e:
                                    print(f"  warm-best: pinned {_nm} failed: {_e}", flush=True)
                                finally:
                                    if _left is not None:
                                        _sig.alarm(0)
                        if _dl:
                            # Under a deadline, cheapest first (the decoder pickers are ~10x
                            # faster than the greedy loop at 75k ops); ranking is unchanged
                            # except for exact ties, which the stable sort breaks by this order.
                            _pk = (heft_schedule, heft_edf_schedule, greedy_reserved_schedule,
                                   greedy_periodic_schedule, greedy_schedule, decomposed_schedule)
                        for f in _pk:
                            _left = (_dl * _dl_share - _elapsed()) if _dl else None
                            if _left is not None and _left <= 1.0:
                                print(f"  warm-best: hint budget spent, skipping {getattr(f, '__name__', f)}", flush=True)
                                continue
                            if _left is not None:
                                def _ring(*_a):
                                    raise _PickerBudget()
                                _sig.signal(_sig.SIGALRM, _ring); _sig.alarm(max(1, int(_left)))
                            try:
                                t_, al_ = f(w)
                                o, ms, _ = _ev(c, t_, al_, True)
                                cands.append(((1 if ms > 0 else 0, ms, o), (t_, al_), f.__name__))
                                print(f"  warm-best: {getattr(f, '__name__', f)} objective={o:.4f} misses={ms} "
                                      f"(elapsed {_elapsed():.0f} s)", flush=True)
                            except _PickerBudget:
                                print(f"  warm-best: {getattr(f, '__name__', f)} stopped at the hint budget", flush=True)
                                continue
                            except Exception as _x:
                                print(f"  cpsat warm-best picker {getattr(f, '__name__', f)}: failed ({_x})", flush=True)
                                continue
                            finally:
                                if _left is not None:
                                    _sig.alarm(0)
                        # k1-gran (2026-12-04), opt-in: XPURT_CPSAT_HINTS=a.json,b.json -- external schedules in
                        # the XPU-RT output format (e.g. hand-built tables re-expressed on this workload's op groups)
                        # join the seed set; ops a hint does not cover take the best constructive picker's placement
                        for _hp in [x for x in os.environ.get("XPURT_CPSAT_HINTS", "").split(",") if x]:
                            try:
                                _H = json.load(open(_hp))["dispatches"]
                                _cmap = {"+".join(sorted(cb)): ci for ci, cb in enumerate(c.combos)}
                                _base = min(cands, key=lambda x: x[0])[1] if cands else None
                                _t = np.array(_base[0], dtype=float) if _base else np.zeros(c.n)
                                _al = np.array(_base[1], dtype=float) if _base else np.zeros((c.n, c.n_combos))
                                _hit = 0
                                for _i, _op in enumerate(c.ops):
                                    _d = _H.get(getattr(_op, "operation_name", None) or "")
                                    if _d is None:
                                        continue
                                    _ci = _cmap.get("+".join(sorted(str(_d["hardware_target"]).split("+"))))
                                    if _ci is None or not np.isfinite(c.dur[_i][_ci]):
                                        if os.environ.get("XPURT_HINT_DEBUG"):
                                            print(f"  hint: {_op.operation_name} on {_d['hardware_target']}: "
                                                  f"{'no such combination' if _ci is None else 'no duration'}", flush=True)
                                        continue
                                    _t[_i] = float(_d["start_time"])
                                    _al[_i] = 0.0
                                    _al[_i][_ci] = 1.0
                                    _hit += 1
                                o, ms, _ = _ev(c, _t, _al, True)
                                _miss = [getattr(_op, "operation_name", None) for _op in c.ops
                                         if (getattr(_op, "operation_name", None) or "") not in _H][:4]
                                print(f"  cpsat warm-best hint file {os.path.basename(_hp)}: {_hit}/{c.n} ops placed from it"
                                      + (f" (not in it: {_miss})" if _miss else ""), flush=True)
                                # with release phases on, the evaluation's unshifted windows misjudge a phased hint:
                                # rank the hint first (k1-gran [D]); otherwise it competes on the usual key
                                # hw-suite H14 (6), opt-in: XPURT_CPSAT_HINTS_FIRST=1 ranks a hint file first when it has no missed window
                                _key = (-1, 0, o) if (os.environ.get("XPURT_CPSAT_PHASE") or (os.environ.get("XPURT_CPSAT_HINTS_FIRST") and ms == 0)) \
                                    else (1 if ms > 0 else 0, ms, o)
                                cands.append((_key, (_t, _al), f"hint:{os.path.basename(_hp)}"))
                            except Exception as _x:
                                print(f"  cpsat warm-best hint file {_hp}: failed ({_x})", flush=True)
                        cands.sort(key=lambda x: x[0])
                        # log only: the ranking of the six constructive pickers (key = any missed periodic window, missed windows, objective makespan)
                        for _k, _, _n in cands:
                            print(f"  cpsat warm-best picker {_n}: has_misses={_k[0]} missed_windows={_k[1]} objective_makespan={_k[2]}", flush=True)
                        if cands:
                            print(f"  cpsat warm-best hint = {cands[0][2]}", flush=True)
                        if os.environ.get("XPURT_CPSAT_HINTS"):
                            print(f"  cpsat warm-best hint key = {cands[0][0] if cands else None}", flush=True)
                        return cands[0][1] if cands else None

                    def _greedy_fn(_w, _cp=_cp):
                        _h = _best(_w)
                        if _dl:
                            _rem = _dl - _elapsed() - _dl_margin
                            if _rem < 5.0:
                                if _h is None:
                                    raise RuntimeError("XPURT_SOLVE_DEADLINE_S: no time left and no hint")
                                print(f"  cpsat skipped: deadline leaves {_rem:.0f} s; returning the hint", flush=True)
                                return _h
                            _tl = min(float(cfg["cpsat_time_limit"]), _rem)
                            print(f"  cpsat time limit {_tl:.0f} s (deadline {_dl:.0f} s, elapsed {_elapsed():.0f} s)", flush=True)
                            _cp = functools.partial(_cp, time_limit=_tl)
                        try:
                            return _cp(_w, warm_start=_h)
                        except RuntimeError as _e:
                            # PREDECLARE A4 (vsros_sweep): with XPURT_CPSAT_FALLBACK=hint, a solve
                            # that returns no schedule within the cap returns the warm-start
                            # hint itself (the best constructive schedule).
                            if os.environ.get("XPURT_CPSAT_FALLBACK") != "hint" or _h is None:
                                raise
                            print(f"  cpsat warm-best FALLBACK to the hint: {_e}", flush=True)
                            return _h
                elif _ws in ("heft", "heft_edf"):
                    _seed = heft_schedule if _ws == "heft" else heft_edf_schedule
                    def _greedy_fn(_w, _cp=_cp, _seed=_seed):
                        return _cp(_w, warm_start=_seed(_w))
                else:
                    _greedy_fn = _cp
                if candidate.split(":")[0] == "agent+cpsat":
                    # Opt-in (2026-12-04): the agent's best checker-passing table is CP-SAT's hint, so the final
                    # solve can only improve on it; where the agent finds none, this candidate is plain `cpsat`.
                    import agent_solver
                    _greedy_fn = agent_solver.make_solver(
                        "agent+cpsat", spec=networks_data, spec_path=networks_json_path,
                        cpsat_fn=_cp, fallback_fn=_greedy_fn,
                        restrict_to_nonperiodic=effective_restrict_makespan_to_nonperiodic)
                if candidate.split(":")[0] == "heur+cpsat":
                    # Opt-in (2026-12-04): the rule-based structure solver's best checker-passing table is CP-SAT's
                    # hint (as agent+cpsat); where no structure passes, this candidate is plain `cpsat`.
                    import heur_solver
                    _greedy_fn = heur_solver.make_solver(
                        "heur+cpsat", spec=networks_data, spec_path=networks_json_path,
                        cpsat_fn=_cp, fallback_fn=_greedy_fn,
                        restrict_to_nonperiodic=effective_restrict_makespan_to_nonperiodic)
            elif candidate.split(":")[0] == "heur":
                # Opt-in (2026-12-04): deterministic rule-based structure proposals (xpu-rt/heur_solver.py), timed by
                # the agent solver's structure-fixed CP-SAT subsolve and checked by its checker; no LLM.
                import heur_solver
                _greedy_fn = heur_solver.make_solver(
                    "heur", spec=networks_data, spec_path=networks_json_path,
                    restrict_to_nonperiodic=effective_restrict_makespan_to_nonperiodic)
            elif candidate.split(":")[0] == "agent":
                # Opt-in (2026-12-04): structure proposals from a Claude Code session, timed by a structure-fixed
                # CP-SAT subsolve and checked here (xpu-rt/agent_solver.py).
                import agent_solver
                _greedy_fn = agent_solver.make_solver(
                    "agent", spec=networks_data, spec_path=networks_json_path,
                    restrict_to_nonperiodic=effective_restrict_makespan_to_nonperiodic)
            else:
                _greedy_fn = greedy_schedule

            combined_workload = None
            t = None
            alpha = None
            prev_counts: dict[str, int] = {}
            # The makespan of every pass, to tell convergence from divergence.
            # The refinement loop is not guaranteed to converge: on several
            # workloads each pass
            # adds periodic instances that push the makespan out, which the next
            # pass answers with still more instances. `greedy` on the QRB5165
            # flowc 4-way workload walks 29 -> 41 -> 71 -> 131 -> 251 ms as
            # --max-periodic-iters goes 1 -> 2 -> 4 -> 8 -> 16, so the cap reads
            # as a quality knob when it is really a divergence multiplier, and
            # the answer it returns covers less periodic demand the longer it
            # runs.
            iterates: list[float] = []
            converged_this_pass = False
            _cand_failed = None
            for it in range(max_periodic_iters):
                print(f"\n--- {candidate} iteration {it + 1} ---")
                combined_workload = _build_workload()
                print(f"  Total operations: {len(combined_workload.operations)}")
                print(f"  Job names: {combined_workload.job_names}")

                try:
                    t, alpha = _greedy_fn(combined_workload)
                except Exception as _e:
                    # In a portfolio one solver failing (CP-SAT UNKNOWN at its time cap, a missing licence)
                    # must not take the others down; a single --solver still raises.
                    if len(candidate_solvers) <= 1:
                        raise
                    _cand_failed = f"{type(_e).__name__}: {_e}"
                    break
                if cfg["sender_ms"]:
                    _t_planned = t
                    t = apply_sender_delay(combined_workload, t, alpha, cfg["sender_ms"])
                    _shift = np.asarray(t) - np.asarray(_t_planned)
                    print(f"  Sender delay {cfg['sender_ms']}: {int((_shift > 1e-9).sum())} of {len(_shift)} "
                          f"ops start later, largest shift {float(_shift.max()) if len(_shift) else 0.0:.4f} ms")

                # Measure makespan, optionally restricted to non-periodic ops
                # (matches the MILP solver's objective when
                # restrict_makespan_to_nonperiodic is on).
                machine_combinations_iter = combined_workload.get_machine_combinations()
                iter_makespan = 0.0
                iter_makespan_all = 0.0
                for i, op in enumerate(combined_workload.operations):
                    combo_idx = int(np.argmax(alpha[i]))
                    dur = op.get_duration_for_combination(
                        combo_idx, machine_combinations_iter, combined_workload.machines
                    )
                    finish = float(t[i]) + float(dur)
                    if finish > iter_makespan_all:
                        iter_makespan_all = finish
                    if effective_restrict_makespan_to_nonperiodic and \
                            _is_periodic_op(combined_workload, op):
                        continue
                    if finish > iter_makespan:
                        iter_makespan = finish
                if effective_restrict_makespan_to_nonperiodic:
                    print(f"  Makespan: {iter_makespan:.2f} ms (non-periodic only; "
                          f"all-ops max-end = {iter_makespan_all:.2f} ms)")
                else:
                    print(f"  Makespan: {iter_makespan:.2f} ms")

                # Refine periodic counts: each periodic net needs
                # ceil(makespan/period) instances. Don't shrink — periodic
                # workloads only need to grow to cover larger makespans.
                needed_counts: dict[str, int] = {}
                for net_id, net_info in networks.items():
                    period = net_info.get("period")
                    window_duration = net_info.get("window_duration")
                    if period is None or window_duration is None:
                        continue
                    try:
                        T = float(period)
                    except (TypeError, ValueError):
                        continue
                    if T <= 0:
                        continue
                    needed = max(1, int(np.ceil(
                        max(iter_makespan, declared_horizon) / T)))
                    if net_id in declared_instances:
                        asked = declared_instances[net_id]
                        if needed > asked:
                            print(f"  Periodic '{net_id}': the schedule runs "
                                  f"to {max(iter_makespan, declared_horizon):.0f} ms, "
                                  f"which would take {needed} instances, but "
                                  f"the workload asks for {asked} — keeping "
                                  f"{asked}")
                        needed = asked
                    current = int(net_info.get("num_instances") or prev_counts.get(net_id, 0))
                    if current == 0:
                        current = sum(
                            1 for n in combined_workload.job_names
                            if isinstance(n, str) and n.startswith(net_id) and n[len(net_id):].isdigit()
                        )
                    print(f"  Periodic '{net_id}': period={T:.0f}ms current={current} needed={needed}")
                    needed_counts[net_id] = needed
                    prev_counts[net_id] = current

                # `prev_counts` holds what this pass was built with;
                # `needed_counts` is what its makespan turned out to require.
                iterates.append(iter_makespan)
                converged_this_pass = all(prev_counts.get(k, 0) >= v
                                          for k, v in needed_counts.items())
                if converged_this_pass:
                    print("  All periodic counts cover makespan — converged.")
                    break
                bumped = []
                for net_id, needed in needed_counts.items():
                    cur = prev_counts.get(net_id, 0)
                    if cur < needed:
                        networks_data["networks"][net_id]["num_instances"] = needed
                        bumped.append((net_id, cur, needed))
                if not bumped:
                    break
                print("  Bumping num_instances:", ", ".join(f"{n}: {a}->{b}" for n, a, b in bumped))
            # A workload with nothing but periodic networks is a legitimate
            # input -- it just has no one-shot work to pack against. The
            # non-periodic makespan is then 0 by construction, and printing it
            # bare claims the schedule has no span when it plainly does. Report
            # the all-operations figure and say why. Keep the
            # "<N> ms (after <k> iteration...)" shape: it is the human-facing
            # summary line and the surrounding tooling matches on it loosely.
            if _cand_failed:
                print(f"  {candidate}: FAILED, left out of the ranking ({_cand_failed})")
                continue
            if effective_restrict_makespan_to_nonperiodic and iter_makespan <= 0.0:
                print(f"\nFinal greedy makespan: {iter_makespan_all:.2f} ms "
                      f"(after {it + 1} iteration{'s' if it else ''}; over all "
                      f"operations, this workload has no non-periodic work)")
            else:
                print(f"\nFinal greedy makespan: {iter_makespan:.2f} ms (after {it + 1} iteration{'s' if it else ''})")

            # The loop breaks as soon as a pass is self-consistent, so reaching
            # the cap with a growing makespan means it never was: the schedule
            # being returned asks for more periodic instances than it contains.
            # Say so — silently handing back the worst pass is what made this
            # look like a tuning knob.
            if not converged_this_pass and len(iterates) > 1 and \
                    iterates[-1] > iterates[0] + 1e-9:
                print(f"  WARN: {candidate} did not converge on this workload — the "
                      f"makespan grew every pass ({iterates[0]:.2f} -> "
                      f"{iterates[-1]:.2f} ms over {len(iterates)} passes) and the "
                      f"schedule returned does not cover its own periodic demand. "
                      f"Raising --max-periodic-iters makes this worse, not better; "
                      f"try --solver auto.")

            # What the price policy settled on for this candidate (the trim
            # below may hand back a new workload object without it).
            _candidate_price_result[candidate] = getattr(
                combined_workload, "core_time_price_result", None)

            # Score the candidate on the schedule it actually ships — the
            # trim drops periodic instances that start after the
            # non-periodic makespan, and it moves the numbers enough that
            # ranking the untrimmed schedules picks the wrong winner.
            if effective_prune_periodic:
                combined_workload, t, alpha = trim_periodic_after_nonperiodic_makespan(
                    combined_workload, t, alpha,
                    horizon_ms=networks_data.get("horizon_ms"),
                )

            # A schedule that lands every periodic instance inside its
            # window beats one that doesn't, however short its makespan: a
            # missed window is a dropped control deadline on the device,
            # not a slower run.
            _misses = 0
            _cand_makespan = 0.0
            _cand_makespan_np = 0.0
            _mc = combined_workload.get_machine_combinations()
            for _i, _op in enumerate(combined_workload.operations):
                _dur = _op.get_duration_for_combination(
                    int(np.argmax(alpha[_i])), _mc, combined_workload.machines)
                _finish = float(t[_i]) + float(_dur)
                _cand_makespan = max(_cand_makespan, _finish)
                if _op.min_start_t is None and _op.max_end_t is None:
                    _cand_makespan_np = max(_cand_makespan_np, _finish)
                elif _op.max_end_t is not None and _finish > float(_op.max_end_t) + 1e-6:
                    _misses += 1
            # Rank on the same figure the run reports as its headline
            # makespan, so the ranking and the summary can't disagree.
            _score_makespan = (_cand_makespan_np
                               if effective_restrict_makespan_to_nonperiodic
                               and _cand_makespan_np > 0
                               else _cand_makespan)
            # Ranking keys, in order: missed windows; then whether the
            # refinement loop actually converged (a non-converged pass returns
            # a schedule holding fewer periodic instances than its own makespan
            # demands — a short makespan bought by not scheduling the work);
            # then the objective makespan; then the end of the whole schedule,
            # since the periodic tail still costs wall time on the device.
            if _seed_solver and candidate == _seed_solver:
                if converged_this_pass:
                    # prev_counts holds what the final (converged) pass was
                    # built with — the fixed point others can start from.
                    _seed_counts = dict(prev_counts)
                    print(f"  seed solver {_seed_solver} converged; seeding the "
                          f"rest from " + ", ".join(f"{k}×{v}" for k, v in
                                                    _seed_counts.items()))
                else:
                    print(f"  seed solver {_seed_solver} did not converge on this "
                          f"workload — falling back to one instance per periodic "
                          f"network, as if unseeded")
                if not _seed_is_candidate:
                    continue          # seeding pass only; do not rank it
            _candidate_results.append(
                (_misses, 0 if converged_this_pass else 1, _score_makespan,
                 _cand_makespan, candidate, combined_workload, t, alpha)
            )
            print(f"  {candidate}: makespan={_score_makespan:.2f} ms "
                  f"(all ops {_cand_makespan:.2f} ms), "
                  f"periodic window misses={_misses}, "
                  f"{'converged' if converged_this_pass else 'DID NOT converge'}")
            if _price_policy is not None:
                # Not part of the ranking; shown so the log says what each
                # candidate costs in core time and in hand-offs.
                try:
                    import handoff_metrics as _hm
                    _tot = _hm.solution_metrics(combined_workload, t, alpha)["totals"]
                    _candidate_handoff[candidate] = _tot
                    _pr = _candidate_price_result.get(candidate) or {}
                    print(f"  {candidate}: total core-ms={_tot['core_ms']:.3f}, "
                          f"hand-offs={_tot['core_changes']} "
                          f"(kind changes {_tot['kind_changes']}, composite "
                          f"dispatches {_tot['composite']}); core_time_price "
                          f"level={_pr.get('level')} tried={_pr.get('tried')}")
                except Exception as _e:
                    print(f"  {candidate}: hand-off metrics unavailable ({_e})")

        # --rank retime: rank by how each table runs (re-timed with the walker's semantics, contention from the
        # memctn file if one is set, every dispatch at its tail allowance / --rank-stress), then by the planned
        # figures. The planned window misses and makespan alone let a makespan-optimal table with no slack win
        # (K3: CP-SAT's optimum missed 97 of 100 50 Hz deadlines on the board; docs/memctn_aot.md).
        if not _candidate_results:
            raise SystemExit("auto: every candidate solver failed; see the FAILED lines above")
        _cand_rk: dict = {}
        if rank == "retime":
            import retime_rank as _rr
            _stress = rank_stress if rank_stress is not None else _rr.stress_from_env()
            for r in _candidate_results:
                try:
                    _cand_rk[r[4]] = _rr.rank_key(r[5], r[6], r[7], _stress)
                except Exception as _e:          # an unrankable table ranks last, with its reason
                    print(f"  {r[4]}: retime ranking unavailable ({_e})")
                    _cand_rk[r[4]] = (10 ** 9, float("inf"))
            for r in _candidate_results:
                print(f"  {r[4]}: re-timed missed-or-dropped instances={_cand_rk[r[4]][0]}, "
                      f"worst lateness/window={_cand_rk[r[4]][1]:+.3f}")
        _candidate_results.sort(key=lambda r: (_cand_rk.get(r[4], (0, 0.0)), r[0], r[1], r[2], r[3]))
        (_misses, _diverged, iter_makespan, _all_makespan, _won,
         combined_workload, t, alpha) = _candidate_results[0]
        if len(_candidate_results) > 1:
            print("\nauto: candidate ranking "
                  "(window misses, converged, makespan, all-ops end):")
            for m, dv, ms, msall, name, *_ in _candidate_results:
                _tot = _candidate_handoff.get(name)
                if name in _cand_rk:
                    print(f"     {name:<16} re-timed: missed-or-dropped={_cand_rk[name][0]} "
                          f"worst lateness/window={_cand_rk[name][1]:+.3f}")
                print(f"  {'->' if name == _won else '  '} {name:<16} "
                      f"misses={m:<4} {'converged' if not dv else 'diverged '} "
                      f"makespan={ms:.2f} ms  all-ops={msall:.2f} ms"
                      + (f"  core-ms={_tot['core_ms']:.3f}  "
                         f"hand-offs={_tot['core_changes']}" if _tot else ""))
            print(f"auto: selected '{_won}'")
            if _misses or _diverged:
                print("auto: WARNING — no candidate produced a fully valid "
                      "schedule for this workload (every one either missed a "
                      "periodic window or returned fewer periodic instances "
                      "than its own makespan needs).")
        solver_used = _won
        _won_price_result = _candidate_price_result.get(_won)

    # Calculate makespan over whatever set the solver objective actually covered.
    # With restrict_makespan_to_nonperiodic the objective is the non-periodic
    # makespan; without it, C_max bounds every operation. Reporting the
    # non-periodic figure unconditionally printed "0.00 ms" for a purely
    # periodic workload and mislabelled the all-operations case, so report the
    # set that was optimised and say which one it is.
    machine_combinations = combined_workload.get_machine_combinations()
    all_completion, nonperiodic_completion = [], []
    for i in range(len(combined_workload.operations)):
        op = combined_workload.operations[i]
        combo_idx = int(np.argmax(alpha[i]))
        dur = op.get_duration_for_combination(combo_idx, machine_combinations, combined_workload.machines)
        finish = float(t[i]) + float(dur)
        all_completion.append(finish)
        if not _is_periodic_op(combined_workload, op):
            nonperiodic_completion.append(finish)

    makespan_all = max(all_completion) if all_completion else 0.0
    if effective_restrict_makespan_to_nonperiodic and nonperiodic_completion:
        makespan = max(nonperiodic_completion)
        label = "Makespan (non-periodic)"
    else:
        makespan = makespan_all
        label = "Makespan (all operations)"

    print(f"\nScheduling completed!")
    print(f"{label}: {makespan:.2f} ms")
    if label.startswith("Makespan (non-periodic)"):
        print(f"Makespan (all operations): {makespan_all:.2f} ms")

    # Build combination labels for display
    def _combo_label(combo: list[str]) -> str:
        core_type = machine_type_prefix(combo[0])
        n = len(combo)
        return f"{n}x{core_type}"

    combo_labels = [_combo_label(c) for c in machine_combinations]

    # Count operations assigned to each combination
    combo_counts = {lbl: 0 for lbl in combo_labels}
    for i in range(len(alpha)):
        combo_idx = int(np.argmax(alpha[i]))
        combo_counts[combo_labels[combo_idx]] += 1

    print("\nCombination assignments:")
    for lbl in combo_labels:
        print(f"  {lbl}: {combo_counts[lbl]} operations")

    # Count operations per network (group by job_id)
    network_stats = {}
    for op_idx, op in enumerate(combined_workload.operations):
        job_id = op.job_id
        if job_id not in network_stats:
            network_stats[job_id] = {
                "name": combined_workload.job_names[job_id] if job_id < len(combined_workload.job_names) else f"Job {job_id}",
                "combo_counts": {lbl: 0 for lbl in combo_labels},
            }

        combo_idx = int(np.argmax(alpha[op_idx]))
        network_stats[job_id]["combo_counts"][combo_labels[combo_idx]] += 1

    print(f"\nPer-network combination assignments:")
    for job_id in sorted(network_stats.keys()):
        stats = network_stats[job_id]
        counts_text = ", ".join(
            f"{lbl}={stats['combo_counts'][lbl]}"
            for lbl in combo_labels if stats['combo_counts'][lbl] > 0
        )
        print(f"  {stats['name'].capitalize()}: {counts_text}")
    
    # Create plot
    os.makedirs("plots", exist_ok=True)
    
    # Count number of jobs (operations with no predecessors)
    num_jobs = sum(1 for op in combined_workload.operations if not op.predecessors)
    
    # Create title showing the networks. Dedup by base model kind (e.g.
    # "mlp_control0".."mlp_control57" -> one "Mlp_control" entry) -- without
    # this, a schedule with many periodic instances produces a title
    # hundreds of characters long, which forces bbox_inches='tight' to
    # blow up the whole figure's canvas to fit it (observed: a 642-dispatch
    # schedule with 58 mlp_control instances rendered a 26113x1768px image
    # that was almost entirely title whitespace).
    network_names = [combined_workload.job_names[i] if i < len(combined_workload.job_names) else f"Job {i}"
                     for i in sorted(set(op.job_id for op in combined_workload.operations))]
    seen_kinds = []
    for name in network_names:
        kind = plot._kind_from_job_name(name)
        if kind not in seen_kinds:
            seen_kinds.append(kind)
    title_networks = " + ".join([kind.capitalize() for kind in seen_kinds])
    
    # Output naming: solver tag + optional `_profiled` suffix.  MILP
    # historically wrote to `plots/iree_combined_schedule_period.png`
    # (a single hardcoded path that got overwritten across runs); the
    # merged path standardizes to `plots/<base>{_greedy}{_profiled}.png`
    # and `schedules/scheduled_<base>{_greedy}{_profiled}.json`.  MILP
    # outputs intentionally have no `_milp` infix so existing consumers
    # (e.g. xpurt_demo's default SCHEDULE_JSON path) keep working.
    input_json_basename = os.path.basename(networks_json_path)
    input_json_name = os.path.splitext(input_json_basename)[0]
    if solver == "greedy":
        solver_tag = "_greedy"
        title_solver = "Greedy "
    elif solver == "greedy_periodic":
        solver_tag = "_greedy_periodic"
        title_solver = "Greedy-periodic "
    elif solver == "greedy_reserved":
        solver_tag = "_greedy_reserved"
        title_solver = "Greedy-reserved "
    elif solver in ("heft", "heft_edf", "pso", "sa", "cpsat", "milp_native", "periodic_pin"):
        solver_tag = f"_{solver}"
        title_solver = f"{solver.upper()} "
    elif solver == "auto":
        # Tagged by the *mode*, not the winner: re-running `--solver auto`
        # is what reproduces this file, and the winner can change when the
        # profile data does.
        solver_tag = "_auto"
        title_solver = f"Auto ({solver_used}) "
    elif solver == "decomposed":
        solver_tag = "_decomposed"
        title_solver = "Decomposed-EDF "
    elif solver in ("agent", "agent+cpsat", "heur", "heur+cpsat"):
        solver_tag = "_" + solver.replace("+", "_")
        title_solver = f"{solver} "
    else:
        solver_tag = ""           # MILP keeps no infix for back-compat
        title_solver = ""
    profiled_tag = "_profiled" if effective_use_profiled else ""
    plot_path = f"plots/{input_json_name}{solver_tag}{profiled_tag}.png"
    json_output_path = f"schedules/scheduled_{input_json_name}{solver_tag}{profiled_tag}.json"
    global LAST_OUTPUT_PATH
    LAST_OUTPUT_PATH = json_output_path
    # Hardware-name labels on the y-axis: instead of "CPU_P#0" / "CPU_E#0",
    # show "gemmini_q31 (CPU_P#0)" / "RVV (CPU_E#0)". Resolves to the
    # bitstream-level identity from the schedule input's profile_hw map.
    # Builds the per-machine-kind label from the generalised profile_hw_map
    # so 3-way (and higher) configs render correctly.
    plot_profile_hw = {k.upper(): v for k, v in profile_hw_map.items()}
    if profile_targets is not None:
        for _kind, _target in profile_targets.items():
            plot_profile_hw.setdefault(_kind, _target)
    plot_profile_hw.setdefault(CPU_P, cpu_p_profile_hw)
    plot_profile_hw.setdefault(CPU_E, cpu_e_profile_hw)
    plot.plot_optimization_schedule(
        combined_workload.get_durations(),
        t,
        alpha,
        num_jobs,
        len(combined_workload.machines),
        combined_workload.machines,
        combined_workload.get_transfer_times(),
        save_path=plot_path,
        plot_title=f"{title_networks} {title_solver}Schedule ({n_cores} cores) (Periodic)",
        workload=combined_workload,
        profile_hw=plot_profile_hw,
    )

    print(f"\nPlot saved to {plot_path}")

    os.makedirs("schedules", exist_ok=True)
    print(f"\nOutputting scheduled JSON...")
    output_scheduled_json(
        combined_workload=combined_workload,
        t=t,
        alpha=alpha,
        output_path=json_output_path,
        profiled_times_p=combined_profiled_p,
        profiled_times_e=combined_profiled_e,
        profile_hw=plot_profile_hw,
        profiled_times_by_network=profiled_by_network,
        combo_impls=combo_impls,
    )
    if solver_used == "periodic_pin":
        import periodic_pin as _pp
        with open(json_output_path) as f:
            _out = json.load(f)
        _out.setdefault("metadata", {})["periodic_pin"] = dict(_pp.LAST_RESULT)
        with open(json_output_path, "w") as f:
            json.dump(_out, f, indent=2)
    _overrun_eps = float(os.environ.get("XPURT_RELEASE_OVERRUN_MARGIN") or 0.0)
    if _price_policy is not None or _overrun_eps > 0.0:
        # What the schedule was solved with. Absent on a solve without these
        # options, so such a schedule is the file it always was.
        with open(json_output_path) as f:
            _out = json.load(f)
        _md = _out.setdefault("metadata", {})
        if _overrun_eps > 0.0:
            _md["release_overrun_margin"] = _overrun_eps
        if _price_policy is not None:
            _pr = _won_price_result
            _md["core_time_price"] = {
                "policy": _price_policy,
                "solver": solver_used,
                "implemented_by_solver": solver_used in _price_solvers,
                **({k: v for k, v in _pr.items() if k != "policy"} if _pr else {}),
            }
        with open(json_output_path, "w") as f:
            json.dump(_out, f, indent=2)
    try:
        import cpsat_scheduler as _cs_mod
        _guards = dict(getattr(_cs_mod, "LAST_GUARDS", {}) or {})
    except Exception:
        _guards = {}
    if _guards:
        # Opt-in CP-SAT model guards (XPURT_DROP_PENALTY_OPTIONS / XPURT_CPSAT_APER_HORIZON):
        # what they did, and the horizon CP-SAT used. Absent when neither is set.
        with open(json_output_path) as f:
            _out = json.load(f)
        _g = dict(_guards)
        _ls = dict(getattr(_cs_mod, "LAST_SOLVE", {}) or {})
        if "horizon" in _ls:
            _g["cpsat_horizon_ms"] = _ls["horizon"]
            _g["cpsat_horizon_sum_of_max_ms"] = _ls["horizon_sum_of_max"]
        _out.setdefault("metadata", {})["cpsat_guards"] = _g
        with open(json_output_path, "w") as f:
            json.dump(_out, f, indent=2)
    if _kind_filter is not None:
        # H9p-h: what the opt-in per-network kind filter removed. Absent when unset.
        with open(json_output_path) as f:
            _out = json.load(f)
        _out.setdefault("metadata", {})["net_kind_filter"] = dict(_kind_filter_stats)
        with open(json_output_path, "w") as f:
            json.dump(_out, f, indent=2)
    if contract is not None:
        with open(json_output_path) as f:
            _out = json.load(f)
        bad = codegen_contract.violations(_out["dispatches"], contract)
        _out.setdefault("metadata", {})["codegen_contract"] = {
            "path": codegen_contract.contract_path(), "violations": bad,
            "shard_kinds": shard_kinds, "module_name_bucket_order": list(_bucket_order)}
        with open(json_output_path, "w") as f:
            json.dump(_out, f, indent=2)
        if bad:
            print(f"WARN: codegen contract: {len(bad)} violation(s); ModelBlaster "
                  f"cannot build this schedule:")
            for v in bad[:10]:
                print(f"  - {v}")
        else:
            print("  codegen contract: schedule satisfies it")

    # Feedback-driven compilation: surface any dispatch-granularity mismatch
    # between periodic and non-periodic jobs in this schedule. Advisory
    # only -- xpu-rt can't split a coarse dispatch itself; this just flags
    # it so a human (or an upstream partitioner) can act on it. Same signal
    # is already embedded in the JSON's metadata["granularity_advice"]; this
    # just makes it visible without opening the file.
    try:
        advice = analyze_granularity(from_workload(combined_workload, t, alpha))
        for a in advice:
            if a.recommended != "unchanged":
                print(f"WARN: granularity advisor -- {a.reason}")
    except Exception as e:
        print(f"warning: granularity advisor failed ({e})")

    return combined_workload, t, alpha

def schedule_with_util_cap(networks_json_path: str, util_cap_cli=None, power_budget_cli=None, power_guard_cli=None,
                           power_replace_cli=None, **kw):
    """schedule_iree_networks under the per-device utilisation cap (xpu-rt/util_cap.py, Q566) and the board power budget
    (xpu-rt/power_budget.py, 2026-12-02).

    No cap and no budget in force for this spec (the default for every target, --util-cap off, hardware.util_cap false;
    the budget is off unless hardware.power_budget or --power-budget gives one): exactly schedule_iree_networks.
    Otherwise the spec as written is solved first; a schedule whose modelled utilisation is within the cap on every
    machine (and, with a budget, whose modelled power above idle is within budget - guard, the guard band of
    power_budget.resolve_guard: --power-guard, hardware.power_guard, default 0.3 W) is left byte-identical and the
    record goes to the sidecar <schedule>.util_cap.json. Otherwise each scheduler.fidelity_ladder step is tried in order
    (a step whose single-kind work alone exceeds the cap, or whose placement-free job power alone exceeds the budget, is
    skipped without solving); the first one within both is written to the spec's own schedule path with metadata.util_cap
    (the step, the derived spec, the walker models of degraded nodes; with a budget also its "power_budget" record).
    None within both: the last solved over-limit schedule of the spec as written (if solved) is moved to
    <schedule>.overcap.json, the sidecars (<schedule>.util_cap.json and <spec>.util_cap.json) say infeasible, and the
    process exits 3. Without a budget every file is as before the budget existed."""
    if not os.path.isabs(networks_json_path):
        networks_json_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), networks_json_path)
    with open(networks_json_path) as f:
        spec = json.load(f)
    caps = util_cap.resolve_caps(spec, util_cap_cli)
    budget = power_budget.resolve_budget(spec, power_budget_cli)
    if caps is None and budget is None:
        return schedule_iree_networks(networks_json_path=networks_json_path, **kw)
    H = float(spec["hyperperiod_ms"])
    if caps is not None:
        print(f"UTILCAP caps={caps} hyperperiod_ms={H}", flush=True)
    pmodel, guard, limit = None, 0.0, None
    if budget is not None:
        pmodel = power_budget.resolve_model(spec)
        guard = power_budget.resolve_guard(spec, power_guard_cli)
        limit = budget - guard              # Q574: plans fit the budget less the guard band
        print(f"POWERBUDGET budget_above_idle_W={budget} guard_W={guard} limit_W={round(limit, 6)} hyperperiod_ms={H}",
              flush=True)
    replace = budget is not None and power_budget.resolve_replace(spec, power_replace_cli)
    lad = util_cap.ladder(spec)
    order = power_budget.walk_order(lad, replace) if budget is not None else lad
    if budget is not None:
        print(f"POWERBUDGET replace_first={replace}", flush=True)
    steps = [None] + order
    tried, out0, res = [], None, None
    ptried = []
    for _k, step in enumerate(steps):
        i = 0 if step is None else 1 + lad.index(step)          # the step's ladder index (file names as before)
        name = "as written" if step is None else step.get("name", f"step {i}")
        S = spec if step is None else util_cap.apply_step(spec, step)
        if caps is not None:
            lb_over = util_cap.lower_bound_over(S, caps)
            if lb_over:
                tried.append({"step": name, "status": "skipped: single-kind work over the cap",
                              "lower_bound_util": util_cap.lower_bound_util(S)})
                print(f"UTILCAP step '{name}': lower bound over the cap {lb_over}: not solved", flush=True)
                continue
        if budget is not None:
            p_lb = power_budget.spec_power(S, pmodel)
            if p_lb is not None and power_budget.over_budget(p_lb, limit):
                ptried.append({"step": name, "status": "skipped: job power over the budget", "jobs_P_W": p_lb})
                tried.append({"step": name, "status": "skipped: job power over the power budget", "jobs_P_W": p_lb})
                print(f"POWERBUDGET step '{name}': job power {p_lb} W over the limit {round(limit, 6)} W: not solved", flush=True)
                continue
        path = networks_json_path
        if step is not None:
            path = os.path.splitext(networks_json_path)[0] + f"__cap{i}.json"
            util_cap.write_json(path, S)
        res = schedule_iree_networks(networks_json_path=path, **kw)
        out = LAST_OUTPUT_PATH
        if step is None:
            out0 = out
        with open(out) as f:
            sched = json.load(f)
        util = util_cap.schedule_util(sched["dispatches"], float(S["hyperperiod_ms"]))   # a step may set its own period
        over = util_cap.over_cap(util, caps) if caps is not None else []
        row = {"step": name, "util": util, "over_cap": [list(x) for x in over]}
        pw = None
        if budget is not None:
            pw = power_budget.schedule_power(S, sched["dispatches"], pmodel)
            row["power_W"] = pw["P_W"]
            row["over_budget"] = power_budget.over_budget(pw["P_W"], limit)
            ptried.append({"step": name, "power": pw, "over_budget": row["over_budget"]})
            print(f"POWERBUDGET step '{name}': P={pw['P_W']} W (limit {round(limit, 6)}) over={row['over_budget']}", flush=True)
        tried.append(row)
        if caps is not None:
            print(f"UTILCAP step '{name}': util={util} over_cap={over}", flush=True)
        if (not over and pw is not None and row["over_budget"] and replace and power_budget.resolve_profile(S)
                and kw.get("solver") == "cpsat"):
            # same-fidelity re-placement: re-solve this step with the profiled dynamic mean-power cap (CP-SAT chooses
            # placements among those the profile offers); accepted when the re-solved plan fits the budget and the cap
            dyn = limit - sum(pw.get("static_W", {}).values())
            pc = os.path.splitext(path)[0] + "__pw.json"
            with open(pc, "w") as f:
                json.dump({"profile": power_budget.resolve_profile(S), "H_ms": float(S["hyperperiod_ms"]),
                           "energy_cap_W": dyn, "peak_cap_W": None}, f)
            old = os.environ.get("XPURT_POWER_CONSTRAINTS")
            os.environ["XPURT_POWER_CONSTRAINTS"] = pc
            try:
                res2 = schedule_iree_networks(networks_json_path=path, **kw)
                out2 = LAST_OUTPUT_PATH
                with open(out2) as f:
                    sched2 = json.load(f)
            except (RuntimeError, SystemExit) as e:     # no plan under the constraint
                sched2, res2 = None, None
                print(f"POWERBUDGET step '{name}': re-placement found no plan ({e})", flush=True)
            finally:
                if old is None:
                    os.environ.pop("XPURT_POWER_CONSTRAINTS", None)
                else:
                    os.environ["XPURT_POWER_CONSTRAINTS"] = old
            if sched2 is not None:
                util2 = util_cap.schedule_util(sched2["dispatches"], float(S["hyperperiod_ms"]))
                over2 = util_cap.over_cap(util2, caps) if caps is not None else []
                pw2 = power_budget.schedule_power(S, sched2["dispatches"], pmodel)
                ob2 = power_budget.over_budget(pw2["P_W"], limit)
                ptried.append({"step": name + " (re-placed)", "power": pw2, "over_budget": ob2})
                tried.append({"step": name + " (re-placed)", "util": util2, "over_cap": [list(x) for x in over2],
                              "power_W": pw2["P_W"], "over_budget": ob2})
                print(f"POWERBUDGET step '{name}' re-placed: P={pw2['P_W']} W (limit {round(limit, 6)}) over={ob2}", flush=True)
                if not over2 and not ob2:
                    res, out, sched, util, pw, over = res2, out2, sched2, util2, pw2, over2
                    row = tried[-1]
                    name = name + " (re-placed)"
        if over or (pw is not None and row["over_budget"]):
            continue
        if (spec.get("hardware") or {}).get("util_cap_no_miss"):      # k1-envelope, opt-in: planned misses reject a step
            nm = util_cap.planned_misses(sched["dispatches"], S)
            tried[-1]["planned_misses"] = nm
            if nm:
                print(f"UTILCAP step '{name}': {nm} jobs late in the plan (solver fallback): rejected", flush=True)
                continue
        if os.environ.get("XPURT_PAIR_FACTORS"):     # k1-gran Q623, opt-in: pairwise measured co-run factors
            import pair_factors
            pr = pair_factors.check(sched["dispatches"], S, pair_factors.load(), cap=max(caps.values()) if caps else 0.91,
                                    stu_margin_ms=float(os.environ.get("XPURT_PAIR_STU_MARGIN_MS", "3")))
            tried[-1]["pair"] = {k: pr[k] for k in ("ok", "n_late", "n_late_past_deadline", "inflated", "prop",
                                                    "stu_margin_ms", "util_inflated")}
            tried[-1]["pair"]["late"] = pr["late"][:40]
            if not pr["ok"]:
                print(f"UTILCAP step '{name}': {pr['n_late']} jobs late under the pair factors "
                      f"({pr['n_late_past_deadline']} past the deadline): rejected", flush=True)
                continue
        lb = util_cap.lower_bound_util(S) if caps is not None else {}
        prec = None
        if budget is not None:
            pst = ("re-placed" if step is None else "degraded, re-placed") if name.endswith("(re-placed)") else \
                ("within_budget" if step is None else "degraded")
            prec = power_budget.record(budget, pmodel, pw, pst, ptried,
                                       power_budget.MODEL_NOTES.get(
                                           (((spec.get("hardware") or {}).get("profile") or {}).get("target") or "").lower()),
                                       guard=guard)
            prec["replace_first"] = replace
        if step is None:            # within the cap (and budget) as written: the schedule stays the file it always was
            rec = util_cap.record(caps or {}, util, [], "within_cap", tried, lb=lb)
            if prec is not None:
                rec["power_budget"] = prec
            util_cap.write_json(util_cap.sidecar_path(out), rec)
            print(f"UTILCAP status=within_cap schedule={out}", flush=True)
            return res
        rec = util_cap.record(caps or {}, util, [], "degraded", tried, chosen=step, spec_path=os.path.abspath(path),
                              nodes=step.get("nodes") or {}, lb=lb)
        if prec is not None:
            rec["power_budget"] = prec
        sched.setdefault("metadata", {})["util_cap"] = rec
        dst = out0 or out.replace(os.path.splitext(os.path.basename(path))[0],
                                  os.path.splitext(os.path.basename(networks_json_path))[0])
        with open(dst, "w") as f:
            json.dump(sched, f, indent=2)
        util_cap.write_json(util_cap.sidecar_path(dst), rec)
        print(f"UTILCAP status=degraded step='{name}' schedule={dst} (solved from {path})", flush=True)
        return res
    t0 = next((t for t in tried if "util" in t), None) if budget is not None else (tried[0] if tried else None)
    rec = util_cap.record(caps or {}, (t0 or {}).get("util", {}), (t0 or {}).get("over_cap", []),
                          "infeasible", tried, lb=util_cap.lower_bound_util(spec) if caps is not None else {})
    if budget is not None:
        rec["power_budget"] = power_budget.record(budget, pmodel, None, "infeasible", ptried, guard=guard)
        rec["power_budget"]["replace_first"] = replace
    if out0 and os.path.exists(out0):
        os.replace(out0, os.path.splitext(out0)[0] + ".overcap.json")
        util_cap.write_json(util_cap.sidecar_path(out0), rec)
    util_cap.write_json(util_cap.sidecar_path(networks_json_path), rec)
    what = "the cap" if budget is None else ("the power budget" if caps is None else "the cap and the power budget")
    print(f"UTILCAP status=infeasible: no fidelity ladder step fits {what} ({len(tried)} tried)", flush=True)
    raise SystemExit(3)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Schedule IREE networks from hierarchical network dependencies JSON file"
    )
    parser.add_argument(
        "--networks-json",
        type=str,
        required=True,
        help="Path to the top-level workload spec JSON (e.g. data/toplevel/networks_mlp10_dronet20_yolov8_firesim_static_q31profile.json)"
    )
    parser.add_argument(
        "--solver",
        type=str,
        default="milp",
        choices=["milp", "milp_native", "greedy", "greedy_periodic",
                 "greedy_reserved", "decomposed", "heft", "heft_edf", "pso",
                 "sa", "cpsat", "agent", "agent+cpsat", "heur", "heur+cpsat", "auto", "periodic_pin"],
        help="Scheduling algorithm. 'periodic_pin' (opt-in) pins each periodic "
             "network whole to one core (one affinity per network, all instances "
             "phase-locked there) and solves only the aperiodic dispatches on the "
             "residual capacity (CP-SAT, --cpsat-time-limit per affinity).  'milp' (default) is the global cvxpy/mosek "
             "solver. 'greedy' is a list-scheduling heuristic with iterative "
             "periodic-instance refinement — fast, no external solver needed, "
             "and suitable for large workloads where the MILP times out. "
             "'greedy_periodic' is the same loop but the per-iter picker "
             "prioritizes non-periodic ops over periodic ones (use for "
             "heterogeneous workloads where the non-periodic critical path "
             "shouldn't be fragmented by periodic instances). "
             "'greedy_reserved' additionally keeps periodic ops off the lanes "
             "the non-periodic jobs need: a periodic op takes the least "
             "contended combination that still meets its deadline rather than "
             "the fastest one. Best default for heterogeneous multi-lane "
             "workloads. 'heft' orders by upward rank instead of earliest "
             "completion (fast and often the shortest makespan, but it is "
             "deadline-blind); 'heft_edf' bands periodic ops above it in "
             "earliest-deadline order. 'pso'/'sa' search a random-key "
             "encoding seeded from every heuristic; 'cpsat' solves the same "
             "problem as a CP model via OR-Tools. 'auto' runs the six "
             "constructive pickers and ranks them on (missed periodic "
             "windows, whether the refinement loop converged, makespan, "
             "total schedule length) — about two seconds even on the largest "
             "workloads here. It optimises for a *valid* schedule, so it will "
             "take a longer makespan to stop missing deadlines; it can never "
             "beat its own best candidate, it just identifies which one that "
             "is without you having to guess.",
    )
    parser.add_argument("--agent-model", default=None,
                        help="(agent / agent+cpsat) Claude Code model alias; default opus (XPURT_AGENT_MODEL).")
    parser.add_argument("--agent-max-usd", type=float, default=None,
                        help="(agent / agent+cpsat) hard $ budget for this solve; default 5 (XPURT_AGENT_MAX_USD).")
    parser.add_argument("--agent-rounds", type=int, default=None,
                        help="(agent / agent+cpsat) proposal rounds per ladder step; default 6 (XPURT_AGENT_ROUNDS).")
    parser.add_argument("--agent-patience", type=int, default=None,
                        help="(agent / agent+cpsat) stop a step after K rounds without improvement; default 2.")
    parser.add_argument("--agent-prompt", default=None,
                        help="(agent / agent+cpsat) prompt template file, e.g. "
                             "examples/solvers/agent_prompt_generic.md (XPURT_AGENT_PROMPT).")
    parser.add_argument("--agent-runs", default=None,
                        help="(agent / agent+cpsat) directory for transcripts / cache / records (XPURT_AGENT_RUNS).")
    parser.add_argument(
        "--seed-solver",
        type=str,
        default=None,
        help="Run this solver first and start every other solver's "
             "periodic-instance refinement from the instance counts it "
             "converged on, instead of from one instance each. Targets the "
             "refinement loop's divergence, where growing the counts pushes "
             "the makespan out faster than it covers it. Overrides "
             "scheduler.seed_solver in the spec.",
    )
    parser.add_argument(
        "--search-budget",
        type=float,
        default=20.0,
        help="(pso/sa only) wall-clock seconds each metaheuristic may spend "
             "per refinement pass (default: 20).",
    )
    parser.add_argument(
        "--cvxpy-solver",
        type=str,
        default=None,
        help="(milp only) which cvxpy backend to solve with. Must handle "
             "boolean variables: MOSEK, HIGHS or SCIPY are the MIP-capable "
             "backends installed here (CLARABEL/SCS/OSQP/DAQP are "
             "continuous-only and will be rejected). Overrides "
             "scheduler.cvxpy_solver in the spec; default MOSEK.",
    )
    parser.add_argument(
        "--reserved-max-slowdown",
        type=float,
        default=None,
        help="(greedy_reserved only) how much slower than its own fastest "
             "lane a periodic op may run in order to stay off a lane the "
             "non-periodic jobs need. Tuned to 2.0 on the spike/FireSim "
             "workloads; the QRB5165 2x-resnet50 workload wants 8.0. "
             "Overrides scheduler.reserved_max_slowdown in the spec.",
    )
    parser.add_argument(
        "--max-periodic-iters",
        type=int,
        default=4,
        help="(greedy only) cap on iterations of the periodic-instance "
             "refinement loop (default: 4).",
    )
    parser.add_argument(
        "--solver-verbosity",
        type=int,
        default=0,
        choices=[0, 1, 2, 3, 4],
        help="(milp only) MOSEK solver verbosity level: 0=silent, 1=errors, "
             "2=warnings, 3=info, 4=detailed progress.",
    )
    parser.add_argument(
        "--time-limit",
        type=float,
        default=None,
        help="(milp only) Maximum MOSEK optimization time in seconds. "
             "Overrides scheduler.time_limit in the workload spec; if neither "
             "is set, 20 s. CP-SAT has its own --cpsat-time-limit.",
    )
    parser.add_argument(
        "--no-milp-native-warm-start",
        action="store_true",
        help="(milp_native only) solve cold instead of warm-starting from "
             "HEFT. Cold is about 2x worse at the same budget and does not "
             "beat the seed it would otherwise have been given; this exists "
             "to measure the difference, not as a recommended setting.",
    )
    parser.add_argument(
        "--cpsat-time-limit",
        type=float,
        default=None,
        help="(cpsat only) seconds CP-SAT may search per refinement pass. "
             "Overrides scheduler.cpsat_time_limit; default 300 s. CP-SAT "
             "rarely proves optimality on these models, so this is the knob "
             "that decides how good its answer is.",
    )
    parser.add_argument(
        "--profiled",
        dest="profiled",
        action="store_true",
        default=True,
        help="Enable profiled runtimes (default: enabled).",
    )
    # Compatibility alias for the previous run_greedy_schedule.py CLI.
    parser.add_argument(
        "--use-profiled",
        dest="profiled",
        action="store_true",
        help="Compat alias for --profiled.",
    )
    parser.add_argument(
        "--no-profiled",
        dest="profiled",
        action="store_false",
        help="Disable profiled runtimes.",
    )
    parser.add_argument(
        "--prune-periods",
        dest="prune_periodic",
        action="store_true",
        default=None,
        help="Enable pruning of periodic operations (override).",
    )
    parser.add_argument(
        "--no-prune-periods",
        dest="prune_periodic",
        action="store_false",
        help="Disable pruning of periodic operations (override).",
    )
    parser.add_argument(
        "--restrict-makespan-to-nonperiodic",
        dest="restrict_makespan_to_nonperiodic",
        action="store_true",
        default=None,
        help="Restrict makespan objective to non-periodic operations (override).",
    )
    parser.add_argument(
        "--include-periodic-in-makespan",
        dest="restrict_makespan_to_nonperiodic",
        action="store_false",
        help="Include periodic operations in makespan objective (override).",
    )
    parser.add_argument(
        "--random-seed",
        type=int,
        default=None,
        help="Seed for synthetic runtime generation. If omitted, uses JSON config (scheduler.random_seed/seed) or 0. Use -1 for nondeterministic.",
    )
    parser.add_argument(
        "--p-core-speedup",
        type=float,
        default=None,
        help="Override P-core speedup factor. If omitted, uses JSON config (hardware/scheduler p_core_speedup) or 1.5.",
    )
    parser.add_argument(
        "--duration-feedback",
        default=None,
        help="Factor file from scripts/update_duration_feedback.py. Each profiled "
             "duration is multiplied by its op's measured/predicted factor "
             "(default 1). Without it the solve is unchanged.",
    )
    parser.add_argument(
        "--calibration",
        default=None,
        help="Calibration file from scripts/calibrated_feedback_loop.py: robust "
             "per-op costs, measured dispatch gap, and harts reserved for networks "
             "that were blocked (xpu-rt/calibration_feedback.py).",
    )
    parser.add_argument(
        "--core-time-price", default=None, metavar="PRICE|auto",
        help=("Price of core time in the decoder family's placement rule (heft, "
              "heft_edf, pso, sa): a combination is chosen by finish + price * "
              "(extra core-ms over the op's cheapest combination) instead of by "
              "finish alone. 'auto' keeps the highest price in 1, 0.5, 0.25, 0 "
              "that misses the fewest periodic windows. With it set, --solver "
              "auto only runs heft and heft_edf. Overrides "
              "scheduler.core_time_price. Default: unset (earliest finish)."),
    )
    parser.add_argument(
        "--release-overrun-margin", type=float, default=None, metavar="EPS",
        help=("F5: score a time-released dispatch (no predecessor) on a core with "
              "the delay it would see if the entry placed just before it overran "
              "by EPS x its duration (decoder family: heft, heft_edf, pso, sa). "
              "Default: off."),
    )
    parser.add_argument(
        "--rank", choices=["plan", "retime"], default="plan",
        help="How --solver auto picks among its candidates: 'plan' (default: planned window misses, then "
             "makespan) or 'retime' (each table re-timed with the walker's semantics and memctn contention "
             "if XPURT_MEMCTN is set, at the tail allowance / --rank-stress; xpu-rt/retime_rank.py).",
    )
    parser.add_argument(
        "--rank-stress", type=float, default=None,
        help="--rank retime without a memctn file: every dispatch runs at this multiple of its planned "
             "duration (default 1.2, XPURT_RANK_STRESS).",
    )
    parser.add_argument(
        "--candidates", default=None,
        help="--solver auto: comma-separated portfolio instead of the default pickers, e.g. "
             "greedy,greedy_reserved,heft,heft_edf,cpsat:cold,cpsat:warmbest.",
    )
    parser.add_argument(
        "--util-cap", default=None, metavar="off|CAP|kind=CAP,...",
        help=("Per-device modelled-utilisation cap (xpu-rt/util_cap.py, Q566). Default: off for every target (the "
              "VENTUNO Q studies ran with htp / gpu / cpu_p / cpu_e 0.91: --util-cap 0.91); hardware.util_cap in "
              "the spec overrides the default, this flag overrides both. Above the cap the solve degrades along "
              "scheduler.fidelity_ladder or exits 3 (infeasible)."),
    )
    parser.add_argument(
        "--power-budget", default=None, metavar="off|W",
        help=("Board power budget in W ABOVE IDLE per plan (xpu-rt/power_budget.py): the plan's modelled mean power over "
              "its hyperperiod (per-job energies x rates + static terms of the device kinds used) must be within it, "
              "else the solve degrades along scheduler.fidelity_ladder (as the utilisation cap) or exits 3. Default: "
              "hardware.power_budget of the spec, else off (output byte-identical)."),
    )
    parser.add_argument(
        "--power-guard", default=None, metavar="W",
        help=("Guard band in W under --power-budget: plans are fitted to budget - guard (default hardware.power_guard, "
              "else 0.3 W; 0 = fit the budget itself). No effect without a budget."),
    )
    parser.add_argument(
        "--power-replace", default=None, metavar="on|off",
        help=("Under --power-budget: try same-fidelity placements first (ladder steps marked same_fidelity, and with a "
              "profiled power model a CP-SAT re-solve under the profiled mean-power cap) before lowering fidelity. "
              "Default: hardware.power_replace, else on with the fitted model, off with an unvalidated profiled model. "
              "No effect without a budget."),
    )
    args = parser.parse_args()
    for _flag, _var in (("agent_model", "XPURT_AGENT_MODEL"), ("agent_max_usd", "XPURT_AGENT_MAX_USD"),
                        ("agent_rounds", "XPURT_AGENT_ROUNDS"), ("agent_patience", "XPURT_AGENT_PATIENCE"),
                        ("agent_prompt", "XPURT_AGENT_PROMPT"), ("agent_runs", "XPURT_AGENT_RUNS")):
        if getattr(args, _flag) is not None:
            os.environ[_var] = str(getattr(args, _flag))
    if args.release_overrun_margin:
        os.environ["XPURT_RELEASE_OVERRUN_MARGIN"] = str(args.release_overrun_margin)
        print(f"  release_overrun_margin: {args.release_overrun_margin}")

    seed = None if args.random_seed is not None and args.random_seed < 0 else args.random_seed

    schedule_with_util_cap(
        args.networks_json,
        util_cap_cli=util_cap.parse_cli(args.util_cap),
        power_budget_cli=power_budget.parse_cli(args.power_budget),
        power_guard_cli=power_budget.parse_guard_cli(args.power_guard),
        power_replace_cli=power_budget.parse_replace_cli(args.power_replace),
        solver=args.solver,
        solver_verbosity=args.solver_verbosity,
        time_limit=args.time_limit,
        random_seed=seed,
        p_core_speedup=args.p_core_speedup,
        use_profiled=args.profiled,
        prune_periodic=args.prune_periodic,
        restrict_makespan_to_nonperiodic=args.restrict_makespan_to_nonperiodic,
        max_periodic_iters=args.max_periodic_iters,
        reserved_max_slowdown=args.reserved_max_slowdown,
        cvxpy_solver=args.cvxpy_solver,
        search_budget=args.search_budget,
        seed_solver=args.seed_solver,
        cpsat_time_limit=args.cpsat_time_limit,
        no_milp_native_warm_start=args.no_milp_native_warm_start,
        duration_feedback=args.duration_feedback,
        calibration=args.calibration,
        core_time_price=args.core_time_price,
        rank=args.rank,
        rank_stress=args.rank_stress,
        candidates=args.candidates,
    )
