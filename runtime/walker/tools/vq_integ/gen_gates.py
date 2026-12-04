#!/usr/bin/env python3
"""vq-integ gates (item 1): one-shot walker tables whose --dump outputs are compared byte for byte with the standalone
tools on the board: gmpc (GPU m2 on hart 18; CPU m2 on the B4 team) vs gmpc_bench --in/--out; emap (CPU hart 3; GPU)
over all 105 recorded frames in order vs emap_bench --dump (last record); hchunk SmolVLA vs htp chunk --out; ft3 student
hddpm vs htp ddpm and NEON ddpm vs k3ir ddpm (same window); vad / asr vs speech_bench --dump (speech build)."""
import os
STUDY_ROOT = os.environ.get("XPURT_STUDY_ROOT", os.path.expanduser("~/xpurt_studies"))  # study work folders, outside the repo
import sys
W = f"{STUDY_ROOT}/vq_integ"
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))                  # runtime/walker/tools
import xw_table as xt  # noqa: E402
D = "/home/arduino/xpurt_vq_integ"
os.makedirs(f"{W}/tabs/gate", exist_ok=True)


def seq(name, node, units, harts, n):
    """n jobs of one node back to back (one-shot table of n epochs, each job after the previous)"""
    e = xt.Entry(id=0, node=node, inst=0, group=0, job=0, u0=0, u1=units, start=0.0, dur=0.1, rem=0.1, rel=0.0, dl=1e3,
                 root=True, cpus=harts, preds=[(0, 1)])
    xt.write_table(f"{W}/tabs/gate/{name}.txt", 0.0, n, 0, 0.0, [(node, node, 0.0, 0.0)], 1, [e], comment=f"vq-integ gate {name}")
    return f"tabs/gate/{name}.txt"


open(f"{W}/tabs/gate_gmpc.models", "w").write("model mpc@G gmpc m2\nmodel mpc gmpc m2\nmodel mpcr@G gmpc m3 1\nmodel mpcr gmpc m3 1\n")
open(f"{W}/tabs/gate_emap.models", "w").write(f"model map@G emap {D}/m/emap/frames_212x120.bin 101 0.04\nmodel map emap {D}/m/emap/frames_212x120.bin 101 0.04\n")
T = {
    "gmpc_gpu": seq("gmpc_gpu", "mpc", 1, [18], 3), "gmpc_cpu": seq("gmpc_cpu", "mpc", 1, [0, 1, 2, 3], 3),
    "gmpcr_gpu": seq("gmpcr_gpu", "mpcr", 1, [18], 2), "gmpcr_cpu": seq("gmpcr_cpu", "mpcr", 1, [0, 1, 2, 3], 2),
    "emap_cpu": seq("emap_cpu", "map", 1, [3], 105), "emap_gpu": seq("emap_gpu", "map", 1, [18], 105),
}
for k, v in T.items():
    print(k, v)
