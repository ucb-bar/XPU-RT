#!/usr/bin/env python3
"""Build a memctn parameter file ahead of time: board constants + a workload's profiles, no board traces.

    memctn_aot_params.py --spec WORKLOAD.json [--hw gen/hw_models/<target>/memctn_hw.json] [--out P.json]
                         [--traffic real|compulsory] [--l2-share 0.5] [--rfo 1]

The board constants come from scripts/memctn_characterize.py (run once per hardware config). For every
network, dispatch and core kind of the spec, xpu-rt/memctn_traffic.py predicts DRAM read / write and L2
operand traffic from the profiled op and shape, and the dispatch's sensitivity from its memory-bound fractions.
The result is a memctn parameter file (xpu-rt/memctn.py) that the solvers use through XPURT_MEMCTN:

    XPURT_MEMCTN=params.json python scripts/run_xpurt_schedule.py --networks-json SPEC --solver heft_edf

--traffic compulsory: bytes = inputs + weights + outputs only, no re-reads, no write-allocate, no L2 term (the
roofline accounting memctn's fitted files start from); for comparison.
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "xpu-rt"))
import memctn_traffic as T  # noqa: E402


def build(spec: dict, hwdoc: dict, traffic: str = "real", l2_share: float = 0.5, rfo: float = 1.0) -> dict:
    hw = spec["hardware"]
    target = hw.get("profile", {}).get("target", "board")
    gen_root = ROOT / hw["profile"]["gen_root"]
    topo, P = hwdoc["topology"], hwdoc["params"]
    oc_tile = {k.upper(): int(v) for k, v in hw.get("memory", {}).get("oc_tile", {}).items()}
    kinds = list(topo["kinds"])
    out = {"_source": f"memctn_aot_params.py --traffic {traffic} --l2-share {l2_share} --rfo {rfo}; board "
                      f"{hwdoc.get('target')} {hwdoc.get('hw_hash')} measured {hwdoc.get('measured')}",
           "kinds": kinds, "machines": topo["machines"], "cpu_cluster": topo["cpu_cluster"],
           "kappa": P["kappa"], "rho": P["rho"], "rho_l2": P["rho_l2"], "cross": P["cross"],
           "lam_l2": P["lam_l2"] if traffic == "real" else {k: 0.0 for k in kinds},
           "pi_w": P["pi_w"], "smax": 5.0,
           "pi": {}, "mu": {}, "bytes": {}, "bytes_k": {}, "bytes_w_k": {}, "l2_mb_k": {}, "mu_g": {},
           "nodes": {}, "_demand": {},
           # producer-aware reads (memctn.MemModel.demand(local=...)): what moving input reads to the L2 needs
           "in_mb_k": {}, "f_k": {},
           "mu_unit": P["mu_unit"], "mu_unit_l2": P.get("mu_unit_l2", P["mu_unit"]),
           "bw_gbps": {k: {"dram_read": v["dram_read"], "l2_read": v["l2_read"]} for k, v in P["bw_gbps"].items()},
           "l2_mb_cluster": {str(d["cluster"]): d["l2_bytes"] / 1e6 for d in topo["domains"]},
           "l2_share": l2_share}
    if traffic == "compulsory":
        out["in_mb_k"] = {}          # the baseline stays producer-blind
    for net in spec["networks"]:
        out["nodes"][net] = net
        out["pi"][net] = {k: 1.0 for k in kinds}
        for kind in kinds:
            phw = next(v for k, v in hw["profile_hw"].items() if k.upper() == kind)
            rows = T.load_profile_rows(gen_root, target, phw, net)
            if not rows:
                continue
            n = max(rows) + 1
            K = topo["kinds"][kind]
            R, W, Q, MU, summ = [0.0] * n, [0.0] * n, [0.0] * n, [0.0] * n, []
            IN, FK = [0.0] * n, [[0.0, 0.0] for _ in range(n)]
            for did, (op, shape, t_ms) in rows.items():
                tr = T.predict_traffic(op, shape, K["l1d_bytes"], K["l2_bytes"] * l2_share,
                                       oc_tile.get(kind, 16), rfo)
                if traffic == "compulsory":
                    t = T.op_tensors(op, shape)
                    tr = T.Traffic(float(t[0] + t[1]) if t else 0.0, float(t[2]) if t else 0.0, 0.0, t is not None)
                gd = T.group_demand(tr, t_ms, P, kind)
                if traffic == "compulsory":
                    gd.mu = P["mu_unit"][kind] * gd.f_dram
                R[did], W[did], Q[did], MU[did] = gd.R_mb, gd.W_mb, gd.Q_mb, gd.mu
                _t = T.op_tensors(op, shape)
                IN[did] = (_t[0] / 1e6) if _t else 0.0          # activation input: written by the producers
                FK[did] = [gd.f_dram, gd.f_l2]
                summ.append((did, op, round(t_ms, 4), round(gd.R_mb, 4), round(gd.W_mb, 4), round(gd.Q_mb, 4),
                             round(gd.f_dram, 4), round(gd.f_l2, 4), round(gd.mu, 6), gd.known))
            out["bytes_k"].setdefault(net, {})[kind] = R
            out["bytes_w_k"].setdefault(net, {})[kind] = W
            out["l2_mb_k"].setdefault(net, {})[kind] = Q
            out["mu_g"].setdefault(net, {})[kind] = MU
            if traffic == "real":
                out["in_mb_k"].setdefault(net, {})[kind] = IN
            out["f_k"].setdefault(net, {})[kind] = FK
            med = statistics.median(MU) if MU else 0.0
            out["mu"].setdefault(net, {}).update({f"{kind}4": med, f"{kind}8": med})
            out["bytes"].setdefault(net, R)
            out["_demand"].setdefault(net, {})[kind] = summ
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--spec", required=True, type=Path)
    ap.add_argument("--hw", type=Path)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--traffic", choices=["real", "compulsory"], default="real")
    ap.add_argument("--l2-share", type=float, default=0.5)
    ap.add_argument("--rfo", type=float, default=1.0)
    a = ap.parse_args()
    spec = json.loads(a.spec.read_text())
    target = spec["hardware"].get("profile", {}).get("target", "board")
    hw = a.hw or ROOT / "gen/hw_models" / target / "memctn_hw.json"
    doc = build(spec, json.loads(Path(hw).read_text()), a.traffic, a.l2_share, a.rfo)
    out = a.out or ROOT / "gen/hw_models" / target / f"memctn_aot_{a.spec.stem}_{a.traffic}.json"
    out.write_text(json.dumps(doc, indent=1) + "\n")
    unknown = sorted({r[1] for net in doc["_demand"].values() for rs in net.values() for r in rs if not r[-1]})
    print(f"wrote {out}" + (f"; op types without a traffic model (zero traffic): {unknown}" if unknown else ""))
    for net, by_k in doc["_demand"].items():
        for kind, rs in by_k.items():
            mus = [r[8] for r in rs]
            fd = [r[6] for r in rs]
            fl = [r[7] for r in rs]
            print(f"  {net:12s} {kind}: {len(rs)} groups, f_dram median {statistics.median(fd):.3f} max "
                  f"{max(fd):.3f}, f_l2 median {statistics.median(fl):.3f} max {max(fl):.3f}, "
                  f"mu median {statistics.median(mus):.4f}")


if __name__ == "__main__":
    main()
