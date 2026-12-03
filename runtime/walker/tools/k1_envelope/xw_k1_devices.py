#!/usr/bin/env python3
"""SpacemiT K1 device model for XPU-RT mode tables (k1-envelope, 2026-12-02): the xw_vq_devices.py gen / spec flow with
the K1's two X60 clusters instead of the VENTUNO Q's devices.

Devices (8 X60 harts at 1.6 GHz, RVV 1.0 VLEN 256 + int8 IME per hart; no NPU, no usable GPU):
  C  cluster 0, XPU-RT machine kind cpu_p, harts 0-3, team widths 1 / 2 / 4 (plan-interpreter / CPU plans)
  E  cluster 1, cpu_e, harts 4-7, widths 1 / 2 / 4 (same core; measured ~5-10 % slower on the students)
  A8 all 8 harts as one team (hardware.combined_devices, timed from PROFILE "C" width "8"): fp16 / fp32 plans only (the
     IME answers on cluster 0, so int8 IME plans have no 8-wide option)
A network's profile is {kind: {width: [group ms, ...]}} as in xw_vq_devices.py (PROFILE kinds "C" / "E"). The utilisation
cap (xpu-rt/util_cap.py) is set in the spec to 0.91 per machine (the VENTUNO value: there is no K1 saturation data).

  xw_k1_devices.py gen PROFILE.json --out GEN
  xw_k1_devices.py spec WORKLOAD.json --gen GEN --out SPEC.json [--cap 0.91]
  xw_k1_devices.py table SCHED.json SPEC.json GROUPS.json --out T.txt [--epochs E --warm W --nodes node=model,...]
      (xw_vq_devices.py's walker table with the K1 hart map: CPU_P#i -> hart i, CPU_E#i -> hart 4 + i)
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import xw_vq_devices as V  # noqa: E402

V.TARGET = "spacemit_k1"
V.KINDS = {
    "C": {"mach": "cpu_p", "hw": "k3ir_x60_c0", "harts": [0, 1, 2, 3], "widths": (1, 2, 4)},
    "E": {"mach": "cpu_e", "hw": "k3ir_x60_c1", "harts": [4, 5, 6, 7], "widths": (1, 2, 4)},
}
V.MACH2K = {v["mach"].upper(): k for k, v in V.KINDS.items()}
V.hart_kind = lambda h: "E" if h >= 4 else "C"


ALL8 = ["CPU_P#0", "CPU_P#1", "CPU_P#2", "CPU_P#3", "CPU_E#0", "CPU_E#1", "CPU_E#2", "CPU_E#3"]


def gen(P, out):
    """V.gen plus the 8-wide cross-cluster team: a node's PROFILE "C" width "8" (measured on harts 0-7) is written as the
    C hw tag's topo_0_..._7, which XPU-RT times a combined device (all 8 harts, hardware.combined_devices) from."""
    rep = V.gen(P, out)
    for node, byk in P.items():
        if node.startswith("_"):
            continue
        nG = max(len(v) for d in byk.values() for v in d.values())
        ms = (byk.get("C") or {}).get("8") or [V.SENTINEL_MS] * nG     # no 8-wide option: XPU-RT's unsupported sentinel
        hw = V.KINDS["C"]["hw"]
        pd = f"{out}/profile/{hw}/{V.TARGET}/{node}/{node}.int8/{node}_{V.TARGET}_{hw}_{node}.int8/topo_0_1_2_3_4_5_6_7"
        os.makedirs(pd, exist_ok=True)
        with open(f"{pd}/results.csv", "w") as f:
            f.write("dispatch_id,module_name,vmfb_path,mlir_path,mean_time,mean_unit,mean_time_ns,returncode,"
                    "log_path,source,op,shape,cycles,cycles_n,cycles_cv_pct,implementation\n")
            for g, t in enumerate(ms):
                f.write(f"{g},{node}$dispatch_{g}_{hw}_walker_group,,,{t:.6f},ms,{t * 1e6:.1f},0,,k1,"
                        f"walker_group,node={node} group={g},0,3,0,xw_interp\n")
        if "8" in (byk.get("C") or {}):
            rep[node]["A8"] = round(sum(ms), 3)
    json.dump({"offered_ms": rep}, open(f"{out}/device_model.json", "w"), indent=1)
    return rep


def spec(W, genroot, out, cap, a8=True):
    S = V.spec(W, genroot, out)
    S["hardware"].pop("serial_devices", None)
    S["hardware"].pop("combined_devices", None)
    dm = json.load(open(f"{genroot}/device_model.json"))["offered_ms"]
    if a8 and any("A8" in v for v in dm.values()):   # an 8-wide team across both clusters
        S["hardware"]["combined_devices"] = [ALL8]
    S["hardware"]["util_cap"] = {"cpu_p": cap, "cpu_e": cap}
    S["hardware"]["util_cap_no_miss"] = True          # a solver hint fallback with late jobs is not a plan
    json.dump(S, open(out, "w"), indent=1)
    return S


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["gen", "spec", "table"])
    ap.add_argument("args", nargs="*")
    ap.add_argument("--out")
    ap.add_argument("--gen")
    ap.add_argument("--cap", type=float, default=0.91)
    ap.add_argument("--no-a8", action="store_true", help="do not offer the 8-wide cross-cluster team")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--warm", type=int, default=2)
    ap.add_argument("--nodes", default="")
    ap.add_argument("--comment", default="")
    a = ap.parse_args()
    if a.cmd == "table":
        V.table(a.args[0], json.load(open(a.args[1])), json.load(open(a.args[2])), a.out, a.epochs, a.warm,
                V.kv(a.nodes), a.comment)
        print(json.dumps(V.predict(a.out), indent=1))
        return
    if a.cmd == "gen":
        print(json.dumps(gen(json.load(open(a.args[0])), a.out), indent=1))
    else:
        spec(a.args[0], a.gen, a.out, a.cap, not a.no_a8)


if __name__ == "__main__":
    main()
