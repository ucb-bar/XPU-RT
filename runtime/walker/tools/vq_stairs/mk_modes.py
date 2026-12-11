#!/usr/bin/env python3
"""vq-stairs-port: mode workloads for the blind -> perceptive switch on the VENTUNO Q (hybrid Go1 stack, C738 stairs mode).
  MB  blind ft3 student `bst` 50 Hz (NPU) + elevation map `map` 10 Hz (one A78C, hart 3)        H 100 ms
  MP  perceptive dg5 ft3 student `pst` 50 Hz (NPU) + map 10 Hz                                  H 100 ms
  MT  perceptive teacher `tea` 50 Hz (offered on the NPU, one A78C, one A55 from the profile) + map 10 Hz   H 100 ms
Deadlines = periods. Profiles: in-walker measurements (PROF.json, gen_prof.py tables, released at the period, p50).
  mk_modes.py PROF.json  -> solve/stairs_<mode>.json, solve/prof_stairs_<mode>.json, solve/groups_stairs.json"""
import json
import sys
W = "/scratch2/dima/vq_stairs_port/solve"
P = json.load(open(sys.argv[1]))
groups = {"bst@H": {"groups": [[0, 373]]}, "pst@H": {"groups": [[0, 373]]}, "map": {"groups": [[0, 1]]},
          "tea@H": {"groups": [[0, P["_units"]["tea@H"]]]}, "tea": {"groups": [[0, P["_units"]["tea"]]]}}
json.dump(groups, open(f"{W}/groups_stairs.json", "w"), indent=1)
for mode, pol in (("MB", "bst"), ("MP", "pst"), ("MT", "tea")):
    nets = {pol: {"id": 0, "period": 20.0, "window_duration": 20.0}, "map": {"id": 1, "period": 100.0, "window_duration": 100.0}}
    prof = {pol: P[pol], "map": P["map"], "_src": P["_src"]}
    wl = {"_comment": f"vq-stairs-port mode {mode}", "hyperperiod_ms": 100.0,
          "scheduler": {"random_seed": 42, "solver_verbosity": 1, "time_limit": 600, "cpsat_time_limit": 600.0, "use_profiled": True,
                        "prune_periodic": False, "restrict_makespan_to_nonperiodic": False, "machine_combination_mode": "shard",
                        "enable_impls": False, "enforce_same_processor_combinations": True},
          "networks": nets, "edges": []}
    json.dump(wl, open(f"{W}/stairs_{mode}.json", "w"), indent=1)
    json.dump(prof, open(f"{W}/prof_stairs_{mode}.json", "w"), indent=1)
    print(mode, {k: v for k, v in prof.items() if k != "_src"})
