"""Ahead-of-time memory traffic of a dispatch, for the memctn contention model (memctn.py).

memctn describes a dispatch by the pressure it puts on the shared memory path and by its sensitivity to the
pressure of others. Fitted from board traces, both need a walker run of every model. This module predicts them
before anything runs, from the dispatch's op type and shape (its profile row), the core's caches and the board
constants measured once by scripts/memctn_characterize.py (gen/hw_models/<target>/memctn_hw.json).

Real traffic, not compulsory bytes. For each op three byte counts are predicted:

    R   DRAM reads   inputs and weights the op must fetch, plus re-reads of a tensor that does not fit the
                     share of the L2 it can count on, plus write-allocate fills of its outputs (rfo);
    W   DRAM writes  its outputs (write-back);
    Q   L2 operand traffic   everything the op streams through its L2 because it does not fit L1: a
                     convolution or linear sweeps its input once per output-channel block
                     (ceil(OC / oc_tile)) unless the input fits in L1.

Times. With the measured solo bandwidths of the core kind (DRAM read / write, L2 read) the op spends
t_D = R / bw_dram_read + W / bw_dram_write on DRAM traffic and t_L2 = Q / bw_l2 on L2 traffic out of its
isolated duration T. Its memory-bound fractions f_D = t_D / T and f_L2 = t_L2 / T (capped so that they sum
to <= 1) give its sensitivity

    mu = mu_unit[kind] * f_D + mu_unit_l2[kind] * f_L2

(mu_unit / mu_unit_l2: slowdown per unit phi(load) of a victim that only streams from DRAM / from L2, fitted
from the characterization sweeps), and its pressure is memctn's own: p = (R + pi_w W) / T and q = Q / T.

Assumptions (stated so they can be checked against board traces, see scripts/memctn_validate.py):
- inputs and weights start in DRAM (a producer on another cluster, or evicted since the previous instance);
- an op may count on `l2_share` of its L2 (other cores of the cluster use the rest);
- `oc_tile` output channels are produced per pass over the input (hardware.memory.oc_tile per kind, default 16);
- elementwise / pooling / concat / resize ops stream their inputs and outputs once.
"""
from __future__ import annotations

import csv
import glob
import math
from dataclasses import dataclass
from pathlib import Path


def _shape(s: str) -> dict:
    out = {}
    for part in (s or "").split(";"):
        k, _, v = part.partition("=")
        if k:
            try:
                out[k.strip()] = int(v)
            except ValueError:
                out[k.strip()] = v
    return out


@dataclass
class Traffic:
    R: float      # DRAM read bytes
    W: float      # DRAM write bytes
    Q: float      # L2 operand bytes
    known: bool   # False: op type not modelled (zero traffic)


def op_tensors(op: str, shape: str):
    """(input bytes, weight bytes, output bytes, output channels, pass-able) of an int8 op, or None."""
    d = _shape(shape)
    g = lambda k, dflt=1: int(d.get(k, dflt)) if isinstance(d.get(k, dflt), int) else dflt  # noqa: E731
    o = op.lower()
    if o.startswith("conv2d"):
        grp = g("G", 1)
        return (g("N") * g("IC") * g("IH") * g("IW"), g("OC") * (g("IC") // grp) * g("KH") * g("KW") + 4 * g("OC"),
                g("N") * g("OC") * g("OH") * g("OW"), g("OC"), True)
    if o.startswith(("linear", "matmul")):
        return g("M") * g("K"), g("K") * g("N") + 4 * g("N"), g("M") * g("N"), g("N"), True
    if o.startswith(("add", "mul")) and "n" in d:
        return 2 * g("n"), 0, g("n"), 0, False
    if "n" in d and isinstance(d["n"], int):
        return g("n"), 0, g("n"), 0, False
    if o.startswith("cat"):
        t = g("N") * g("H") * g("W") * g("C_total")
        return t, 0, t, 0, False
    if o.startswith(("maxpool", "avgpool")):
        return g("N") * g("C") * g("IH") * g("IW"), 0, g("N") * g("C") * g("OH") * g("OW"), 0, False
    if o.startswith(("batchnorm", "layernorm", "rmsnorm")):
        t = g("N") * g("C") * g("H") * g("W")
        return t, 8 * g("C"), t, 0, False
    if o.startswith("upsample"):
        s = g("scale", 2)
        t = g("N") * g("C") * g("IH") * g("IW")
        return t, 0, t * s * s, 0, False
    return None


def predict_traffic(op: str, shape: str, l1: int, l2_eff: float, oc_tile: int = 16, rfo: float = 1.0) -> Traffic:
    t = op_tensors(op, shape)
    if t is None:
        return Traffic(0.0, 0.0, 0.0, False)
    I, Wt, O, OC, passes = t
    n_pass = max(1, math.ceil(OC / max(1, oc_tile))) if passes else 1
    in_l2_reads = n_pass if (passes and I > l1 // 2) else 1        # input re-streamed from L2 per OC block
    in_dram_reads = n_pass if (passes and I > l2_eff) else 1        # ... and from DRAM if it overflows the L2 share
    R = Wt + I * in_dram_reads + rfo * O
    W = float(O)
    Q = Wt + I * in_l2_reads + O * (1.0 + rfo)
    return Traffic(float(R), W, float(Q), True)


@dataclass
class GroupDemand:
    R_mb: float
    W_mb: float
    Q_mb: float
    f_dram: float
    f_l2: float
    mu: float
    known: bool


def group_demand(tr: Traffic, T_ms: float, hw: dict, kind: str) -> GroupDemand:
    """Sensitivity and memory fractions of one dispatch on one core kind (hw = memctn_hw.json "params")."""
    bw = hw["bw_gbps"][kind]
    T_ns = max(T_ms * 1e6, 1e-9)
    t_d = tr.R / bw["dram_read"] + tr.W / bw["dram_write"]            # bytes / (GB/s) = ns
    t_l2 = tr.Q / bw["l2_read"]
    f_d = min(1.0, t_d / T_ns)
    f_l2 = min(1.0 - f_d, t_l2 / T_ns)
    mu = hw["mu_unit"][kind] * f_d + hw.get("mu_unit_l2", hw["mu_unit"])[kind] * f_l2
    return GroupDemand(tr.R / 1e6, tr.W / 1e6, tr.Q / 1e6, f_d, f_l2, mu, tr.known)


def load_profile_rows(gen_root: str | Path, target: str, profile_hw: str, net: str, topo: str = "topo_0"):
    """Rows of a network's single-core profile: {dispatch_id: (op, shape, mean ms)}."""
    pats = sorted(glob.glob(str(Path(gen_root) / "profile" / profile_hw / target / net / "*" / "*" / topo /
                                "results.csv")))
    out = {}
    for p in pats[:1]:
        for r in csv.DictReader(open(p)):
            try:
                out[int(r["dispatch_id"])] = (r.get("op", ""), r.get("shape", ""), float(r["mean_time_ns"]) / 1e6)
            except (KeyError, ValueError):
                continue
    return out
