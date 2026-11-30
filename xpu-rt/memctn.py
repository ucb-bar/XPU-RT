"""Shared-memory contention model for XPU-RT (resource model only; no solver code).

A dispatch d -- one op group of a model on a gang of cores of one kind -- is described by a `Demand`:

    p_d   pressure it puts on the shared memory path while it runs (GB/s-equivalent; with "bytes_w" the reads and
          the writes are weighed separately, p_d = (pi * read MB + pi_w[kind] * write MB) / T_d):
          p_d = pi[model][kind] * bytes[model][group] / T_d
          bytes = compulsory DRAM bytes of the group (roofline accounting), T_d = isolated duration on that gang;
          pi = fitted share of those bytes that reaches the shared path (L2 reuse, prefetch, write-back).
    mu_d  sensitivity: slowdown per unit of phi(load), fitted per (model, kind, width bucket).
    q_d   L2 intensity: GMAC of the group / T_d (operand streaming through the shared L2 of a cluster).
    kind, clusters   core kind ("X" / "A") and the L2 clusters (cpu // 4) the gang touches.

The load a victim v sees from the set R of other running dispatches is

    L_v = sum_{a in R} c(v, a) * p_a,   c = cross[kind] across kinds (default 1), rho[kind] same kind / other L2 cluster,
                                        rho_l2[kind] same kind sharing an L2 cluster
          + sum_{a sharing an L2 cluster with v} lam_l2[kind] * q_a      (per-cluster L2 bandwidth)

and its instantaneous slowdown (time dilation) is

    s_v = 1 + mu_v * phi(L_v),  phi(L) = L / (1 - L / kappa)  (queueing-style knee at kappa; continued linearly
                                                            with the slope at L = 0.8 kappa beyond that point), s_v <= smax.

A dispatch progresses at rate 1 / s_v(t): its duration under contention solves  integral dt / s_v(t) = T_v.

Solvers do not see any of the above; they use the `Ledger` (list scheduling: stretch / harm / commit) and
`retime` (a fluid re-timing of a whole schedule), both in memctn_sched.py.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass

KINDS = ("X", "A")      # K3 default; a parameter file may name its own kinds ("kinds": [...], e.g. VENTUNO B/L/H/G)


@dataclass(frozen=True)
class Demand:
    p: float            # pressure (GB/s-equivalent)
    mu: float           # sensitivity
    kind: str           # "X" or "A"
    clusters: frozenset  # L2 cluster ids
    q: float = 0.0      # L2 intensity (GMAC/s of the group's IME / vector work: operand streaming through L2)


def width_bucket(w: int) -> str:
    return "8" if w >= 8 else "4"


class MemModel:
    def __init__(self, params: dict):
        self.P = params
        KINDS = tuple(params.get("kinds", globals()["KINDS"]))
        self.kinds = KINDS
        self.kappa = float(params["kappa"])
        self.rho = {k: float(params["rho"][k]) for k in KINDS}
        self.cross = {k: float(params.get("cross", {}).get(k, 1.0)) for k in KINDS}   # other-kind coupling
        self.rho_l2 = {k: float(params.get("rho_l2", params["rho"])[k]) for k in KINDS}
        self.pi = params["pi"]
        self.mu = params["mu"]
        self.bytes = params["bytes"]
        self.gmacs = params.get("gmacs", {})
        self.bytes_w = params.get("bytes_w", {})      # write MB per group (then "bytes" holds the reads)
        self.pi_w = {k: float(params.get("pi_w", {}).get(k, 0.0)) for k in KINDS}
        self.lam_l2 = {k: float(params.get("lam_l2", {}).get(k, 0.0)) for k in KINDS}
        self.cluster_size = int(params.get("cluster_size", 4))
        # Ahead-of-time parameter files (scripts/memctn_aot_params.py) carry, per model, kind and group: predicted
        # DRAM read / write MB ("bytes_k" / "bytes_w_k"), L2 operand MB ("l2_mb_k", q = MB / T in GB/s) and the
        # group's own sensitivity ("mu_g"), plus an explicit cpu -> L2 cluster map ("cpu_cluster"). Each is used
        # where present; otherwise the per-model fields above apply, bit for bit as before.
        self.bytes_k = params.get("bytes_k", {})
        self.bytes_w_k = params.get("bytes_w_k", {})
        self.l2_mb_k = params.get("l2_mb_k", {})
        self.mu_g = params.get("mu_g", {})
        self.cpu_cluster = {int(c): int(v) for c, v in params.get("cpu_cluster", {}).items()}
        # Producer-aware reads (memctn-AOT files): per (model, kind, group) the activation input MB ("in_mb_k") and
        # the DRAM / L2 time fractions ("f_k": [f_dram, f_l2]); per kind the unit sensitivities and the solo DRAM /
        # L2 read bandwidths; per L2 cluster its size ("l2_mb_cluster") and the share an op can count on.
        self.in_mb_k = params.get("in_mb_k", {})
        self.f_k = params.get("f_k", {})
        self.mu_unit = params.get("mu_unit", {})
        self.mu_unit_l2 = params.get("mu_unit_l2", {})
        self.bw = params.get("bw_gbps", {})
        self.l2_mb_cluster = {int(c): float(v) for c, v in params.get("l2_mb_cluster", {}).items()}
        self.l2_share = float(params.get("l2_share", 0.5))
        self.producer_aware = bool(self.in_mb_k and self.f_k and self.mu_unit and self.bw)
        self.smax = float(params.get("smax", 3.0))       # cap on the instantaneous slowdown (extrapolation guard)
        self._knee = 0.8 * self.kappa
        self._phi_knee = self._knee / (1 - self._knee / self.kappa)
        self._dphi_knee = 1.0 / (1 - self._knee / self.kappa) ** 2

    @classmethod
    def from_json(cls, path: str) -> "MemModel":
        return cls(json.load(open(path)))

    # --- demand ---------------------------------------------------------------------------------------------
    @staticmethod
    def _per_kind(table: dict, model: str, kind: str, group: int):
        lst = table.get(model, {}).get(kind)
        return float(lst[group]) if lst is not None and group < len(lst) and lst[group] is not None else None

    def cluster_of(self, cpu: int) -> int:
        return self.cpu_cluster.get(cpu, cpu // self.cluster_size)

    def demand(self, model: str, group: int, kind: str, cpus, t_iso: float, local: float = 0.0) -> Demand:
        """`local` (0..1): the share of the group's activation input whose producer ran on the same L2 cluster and
        is still there, so it is read from the L2 instead of DRAM: that much read traffic moves from the DRAM
        pressure p to the L2 intensity q, and the sensitivity is re-split between the DRAM and L2 unit
        sensitivities. local = 0 (or a file without producer-aware fields) is the plain demand."""
        cpus = tuple(cpus)
        w = len(cpus)
        mb = self._per_kind(self.bytes_k, model, kind, group)
        if mb is None:
            b = self.bytes.get(model)
            mb = float(b[group]) if b is not None and group < len(b) else 0.0
        pi = float(self.pi.get(model, {}).get(kind, 0.0))
        p = pi * mb / t_iso if t_iso > 0 else 0.0          # MB / ms = GB/s
        wmb = self._per_kind(self.bytes_w_k, model, kind, group)
        if wmb is None:
            bw = self.bytes_w.get(model)
            wmb = float(bw[group]) if bw is not None and group < len(bw) else None
        if wmb is not None and t_iso > 0:                  # writes weigh by their own share (source kind)
            p += self.pi_w[kind] * wmb / t_iso
        mu = self._per_kind(self.mu_g, model, kind, group)
        if mu is None:
            mu = float(self.mu.get(model, {}).get(f"{kind}{width_bucket(w)}", 0.0))
        l2 = self._per_kind(self.l2_mb_k, model, kind, group)
        if l2 is not None:
            q = l2 / t_iso if t_iso > 0 else 0.0           # MB / ms = GB/s of operand traffic through the L2
        else:
            g2 = self.gmacs.get(model)
            q = (1000.0 * float(g2[group]) / t_iso) if (g2 is not None and group < len(g2) and t_iso > 0) else 0.0
        clusters = frozenset(self.cluster_of(c) for c in cpus)
        if local > 0.0 and self.producer_aware and t_iso > 0:
            inb = self._per_kind(self.in_mb_k, model, kind, group)
            fk = self.f_k.get(model, {}).get(kind)
            bw = self.bw.get(kind)
            if inb and fk is not None and group < len(fk) and fk[group] is not None and bw:
                d_mb = min(1.0, local) * inb                          # MB read from L2 instead of DRAM
                p = max(0.0, p - d_mb / t_iso)
                q = q + d_mb / t_iso
                f_d, f_l2 = fk[group]
                f_d2 = max(0.0, f_d - d_mb / (bw["dram_read"] * t_iso))
                f_l22 = min(1.0 - f_d2, f_l2 + d_mb / (bw["l2_read"] * t_iso))
                mu = (float(self.mu_unit.get(kind, 0.0)) * f_d2
                      + float(self.mu_unit_l2.get(kind, self.mu_unit.get(kind, 0.0))) * f_l22)
        return Demand(p=p, mu=mu, kind=kind, clusters=clusters, q=q)

    # --- interaction ----------------------------------------------------------------------------------------
    def coupling(self, v: Demand, a: Demand) -> float:
        if v.kind != a.kind:
            return self.cross[v.kind]
        if v.clusters & a.clusters:
            return self.rho_l2[v.kind]
        return self.rho[v.kind]

    def contrib(self, v: Demand, a: Demand) -> float:
        """Load a puts on victim v: its memory-path pressure through the coupling, plus, when the two share an
        L2 cluster, its L2 operand-streaming intensity (the per-cluster L2 bandwidth is a resource of its own:
        k3_hwchar, ~42 GB/s per X100 cluster at 4 IME cores)."""
        L = self.coupling(v, a) * a.p
        if a.q > 0.0 and v.kind == a.kind and (v.clusters & a.clusters):
            L += self.lam_l2[v.kind] * a.q
        return L

    def phi(self, L: float) -> float:
        if L <= 0.0:
            return 0.0
        if L < self._knee:
            return L / (1.0 - L / self.kappa)
        return self._phi_knee + self._dphi_knee * (L - self._knee)

    def slowdown_at(self, v: Demand, L: float) -> float:
        return min(1.0 + v.mu * self.phi(L), self.smax)

    def load(self, v: Demand, others) -> float:
        return sum(self.contrib(v, a) for a in others)

    def tail(self, model: str, kind: str) -> float:
        """Tail allowance: a high quantile of measured / predicted duration (run-to-run variation the mean model
        leaves out); "tail_default" (else 1) when not calibrated for this model and kind."""
        return float(self.P.get("tail", {}).get(model, {}).get(kind, self.P.get("tail_default", 1.0)))

    def slowdown(self, v: Demand, others) -> float:
        return self.slowdown_at(v, self.load(v, others))
