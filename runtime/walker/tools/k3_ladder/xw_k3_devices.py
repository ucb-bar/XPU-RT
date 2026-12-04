#!/usr/bin/env python3
"""SpacemiT K3 device model for XPU-RT mode tables (k3-ladder, 2026-12-03): the xw_k1_devices.py gen / spec flow with the
K3's two core clusters.

Devices (16 harts; RVV 1.0 + int8 IME on both kinds):
  X  X100 cores 0-7 (VLEN 256), XPU-RT machine kind cpu_p, team widths 1 / 2 / 4 / 8
  A  A100 "AI" cores 8-15 (VLEN 1024; threads reach them only through /proc/set_ai_thread), cpu_e, widths 1 / 2 / 4 / 8
No cross-cluster team: the plan interpreter keeps one pool per cluster (core-kind kernels, the A100 placement rule).
A network's profile is {kind: {width: [group ms, ...]}} (kinds "X" / "A"); a width a kind does not offer is written with
XPU-RT's unsupported sentinel. The utilisation cap (xpu-rt/util_cap.py) is 0.91 per machine (the VENTUNO / K1 value:
no K3 saturation data), with the planned-miss check on (util_cap_no_miss: a hint fallback with late jobs is not a plan).

  xw_k3_devices.py gen PROFILE.json --out GEN
  xw_k3_devices.py spec WORKLOAD.json --gen GEN --out SPEC.json [--cap 0.91]
"""
import argparse
import json
import os
import re
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import xw_vq_devices as V  # noqa: E402

V.TARGET = "spacemit_k3"
V.KINDS = {
    "X": {"mach": "cpu_p", "hw": "k3ir_x100", "harts": list(range(8)), "widths": (1, 2, 4, 8)},
    "A": {"mach": "cpu_e", "hw": "k3ir_a100", "harts": list(range(8, 16)), "widths": (1, 2, 4, 8)},
}
V.MACH2K = {v["mach"].upper(): k for k, v in V.KINDS.items()}
V.hart_kind = lambda h: "A" if h >= 8 else "X"
V.entry_kind = lambda harts: V.hart_kind(harts[0])


def _machine_hart(m):
    k, i = re.match(r"(CPU_P|CPU_E)#(\d+)", m).groups()
    return V.KINDS[V.MACH2K[k]]["harts"][int(i)]


V.machine_hart = _machine_hart
HDR = ("dispatch_id,module_name,vmfb_path,mlir_path,mean_time,mean_unit,mean_time_ns,returncode,"
       "log_path,source,op,shape,cycles,cycles_n,cycles_cv_pct,implementation\n")


def gen(P, out):
    """profile tree for widths 1..8 of both kinds (xw_vq_devices.gen covers widths 1..4 only)"""
    rep = {}
    for node, byk in P.items():
        if node.startswith("_"):
            continue
        nG = max(len(v) for d in byk.values() for v in d.values())
        d = f"{out}/vmfb/{node}/{V.TARGET}/xrt/{node}.int8"
        os.makedirs(d, exist_ok=True)
        disp = {f"dispatch_{g}": {"id": g, "ordinal": 1, "total": 1, "dependencies": [f"dispatch_{g - 1}"] if g else []}
                for g in range(nG)}
        json.dump({"dot_file": "", "dispatches": disp}, open(f"{d}/{node}.int8_dispatch_graph.json", "w"), indent=1)
        rep[node] = {"groups": nG}
        for kind, K in V.KINDS.items():
            for w in range(1, 9):
                ms = (byk.get(kind) or {}).get(str(w)) if w in K["widths"] else None
                if ms is not None and len(ms) != nG:
                    ms = None
                if ms is not None:
                    rep[node][f"{kind}{w}"] = round(sum(ms), 3)
                ms = ms or [V.SENTINEL_MS] * nG
                topo = "topo_" + "_".join(str(i) for i in range(w))
                pd = f"{out}/profile/{K['hw']}/{V.TARGET}/{node}/{node}.int8/{node}_{V.TARGET}_{K['hw']}_{node}.int8/{topo}"
                os.makedirs(pd, exist_ok=True)
                with open(f"{pd}/results.csv", "w") as f:
                    f.write(HDR)
                    for g, t in enumerate(ms):
                        f.write(f"{g},{node}$dispatch_{g}_{K['hw']}_walker_group,,,{t:.6f},ms,{t * 1e6:.1f},0,,k3,"
                                f"walker_group,node={node} group={g},0,3,0,xw_interp\n")
    json.dump({"offered_ms": rep}, open(f"{out}/device_model.json", "w"), indent=1)
    return rep


def spec(W, genroot, out, cap):
    S = V.spec(W, genroot, out)
    S["hardware"].pop("serial_devices", None)
    S["hardware"].pop("combined_devices", None)
    S["hardware"]["util_cap"] = {"cpu_p": cap, "cpu_e": cap}
    S["hardware"]["util_cap_no_miss"] = True
    json.dump(S, open(out, "w"), indent=1)
    return S


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["gen", "spec"])
    ap.add_argument("args", nargs="*")
    ap.add_argument("--out")
    ap.add_argument("--gen")
    ap.add_argument("--cap", type=float, default=0.91)
    a = ap.parse_args()
    if a.cmd == "gen":
        print(json.dumps(gen(json.load(open(a.args[0])), a.out), indent=1))
    else:
        spec(a.args[0], a.gen, a.out, a.cap)


if __name__ == "__main__":
    main()
