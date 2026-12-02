"""spec.py WORKDIR: XPU-RT specs for the forest_dog networks on the VENTUNO Q NPU, as in the board-in-the-loop run.
The camera frame arrives every 100 ms; CLIPSeg, Depth Anything V2 and YOLOv8n run on it, ViPlanner after CLIPSeg and
Depth Anything V2. Each network is one whole QNN context on one HTP lane (walker qrun), costed by its isolated walker
profile ($WORKDIR/gen).
  forest_dog_vq.json      every deadline 100 ms (the frame period)
  forest_dog_vq_y10.json  YOLO deadline 10 ms: person detection first, for the safety layer"""
import json, os, sys
W = sys.argv[1]
S = {"_comment": __doc__.split("\n")[1] + " " + __doc__.split("\n")[2],
     "hyperperiod_ms": 100.0,
     "hardware": {"machines": {"htp": 1}, "profile_hw": {"htp": "qnn_htp_v75"},
                  "profile": {"target": "qcs8275", "topo_tag_override": False, "gen_root": "gen"}, "p_core_speedup": 1.0},
     "scheduler": {"random_seed": 42, "solver_verbosity": 1, "time_limit": 120, "cpsat_time_limit": 120.0,
                   "use_profiled": True, "prune_periodic": True, "restrict_makespan_to_nonperiodic": False,
                   "machine_combination_mode": "shard", "enable_impls": False, "enforce_same_processor_combinations": True},
     "networks": {}, "edges": [{"from": "da2", "to": "viplanner"}, {"from": "clipseg", "to": "viplanner"}]}
for i, n in enumerate(["da2", "clipseg", "viplanner", "yolo"]):
    S["networks"][n] = {"id": i, "identifier": n, "period": 100.0, "window_duration": 100.0, "num_instances": 1,
                        "dispatch_deps_path": f"gen/vmfb/{n}/qcs8275/xrt/{n}.int8/{n}.int8_dispatch_graph.json"}
json.dump(S, open(os.path.join(W, "forest_dog_vq.json"), "w"), indent=1)
S["networks"]["yolo"]["window_duration"] = 10.0
S["_comment"] += " YOLO deadline 10 ms."
json.dump(S, open(os.path.join(W, "forest_dog_vq_y10.json"), "w"), indent=1)
