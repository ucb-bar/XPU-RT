#!/usr/bin/env python3
"""mk_nodegen.py PROFILE.json OUT: node-level XPU-RT gen tree (one dispatch per job = sum of the node's group
times per kind and width), for the emu arm's node-level schedules with the new kernels."""
import json, sys
sys.path.insert(0, "/scratch2/dima/k3_mmkopt/modelblaster/harness_k3ir")
import mm_tools as mt
P = json.load(open(sys.argv[1]))["profile"]
P2 = {m: {k: {w: [round(sum(v), 4)] for w, v in byw.items()} for k, byw in byk.items()} for m, byk in P.items()}
mt.write_gen(P2, {"loco": "loco", "viplanner": "vipl", "clipseg": "clip", "da2_depth_2hz": "da2", "smolvla": "svla"},
             sys.argv[2])
