"""Shared-memory contention model for XPU-RT (resource model only; no solver code).

A dispatch d -- one op group of a model on a gang of cores of one kind -- is described by a `Demand`:

    p_d   pressure it puts on the shared memory path while it runs (GB/s-equivalent):
          p_d = pi[model][kind] * bytes[model][group] / T_d
          bytes = compulsory DRAM bytes of the group (roofline accounting), T_d = isolated duration on that gang;
          pi = fitted share of those bytes that reaches the shared path (L2 reuse, prefetch, write-back).
    mu_d  sensitivity: slowdown per unit of phi(load), fitted per (model, kind, width bucket).
    kind, clusters   core kind ("X" / "A") and the L2 clusters (cpu // 4) the gang touches.

The load a victim v sees from the set R of other running dispatches is

    L_v = sum_{a in R} c(v, a) * p_a,   c = 1 across kinds, rho[kind] same kind / other L2 cluster,
                                        rho_l2[kind] same kind sharing an L2 cluster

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

KINDS = ("X", "A")


@dataclass(frozen=True)
class Demand:
    p: float            # pressure (GB/s-equivalent)
    mu: float           # sensitivity
    kind: str           # "X" or "A"
    clusters: frozenset  # L2 cluster ids


def width_bucket(w: int) -> str:
    return "8" if w >= 8 else "4"


class MemModel:
    def __init__(self, params: dict):
        self.P = params
        self.kappa = float(params["kappa"])
        self.rho = {k: float(params["rho"][k]) for k in KINDS}
        self.rho_l2 = {k: float(params.get("rho_l2", params["rho"])[k]) for k in KINDS}
        self.pi = params["pi"]
        self.mu = params["mu"]
        self.bytes = params["bytes"]
        self.cluster_size = int(params.get("cluster_size", 4))
        self.smax = float(params.get("smax", 3.0))       # cap on the instantaneous slowdown (extrapolation guard)
        self._knee = 0.8 * self.kappa
        self._phi_knee = self._knee / (1 - self._knee / self.kappa)
        self._dphi_knee = 1.0 / (1 - self._knee / self.kappa) ** 2

    @classmethod
    def from_json(cls, path: str) -> "MemModel":
        return cls(json.load(open(path)))

    # --- demand ---------------------------------------------------------------------------------------------
    def demand(self, model: str, group: int, kind: str, cpus, t_iso: float) -> Demand:
        cpus = tuple(cpus)
        w = len(cpus)
        b = self.bytes.get(model)
        mb = float(b[group]) if b is not None and group < len(b) else 0.0
        pi = float(self.pi.get(model, {}).get(kind, 0.0))
        p = pi * mb / t_iso if t_iso > 0 else 0.0          # MB / ms = GB/s
        mu = float(self.mu.get(model, {}).get(f"{kind}{width_bucket(w)}", 0.0))
        return Demand(p=p, mu=mu, kind=kind, clusters=frozenset(c // self.cluster_size for c in cpus))

    # --- interaction ----------------------------------------------------------------------------------------
    def coupling(self, v: Demand, a: Demand) -> float:
        if v.kind != a.kind:
            return 1.0
        if v.clusters & a.clusters:
            return self.rho_l2[v.kind]
        return self.rho[v.kind]

    def phi(self, L: float) -> float:
        if L <= 0.0:
            return 0.0
        if L < self._knee:
            return L / (1.0 - L / self.kappa)
        return self._phi_knee + self._dphi_knee * (L - self._knee)

    def slowdown_at(self, v: Demand, L: float) -> float:
        return min(1.0 + v.mu * self.phi(L), self.smax)

    def load(self, v: Demand, others) -> float:
        return sum(self.coupling(v, a) * a.p for a in others)

    def tail(self, model: str, kind: str) -> float:
        """Tail allowance: a high quantile of measured / predicted duration (run-to-run variation the mean model
        leaves out); 1 when not calibrated."""
        return float(self.P.get("tail", {}).get(model, {}).get(kind, 1.0))

    def slowdown(self, v: Demand, others) -> float:
        return self.slowdown_at(v, self.load(v, others))
