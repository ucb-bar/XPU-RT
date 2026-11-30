"""Rank finished schedules by how they run, not by how they were planned.

Every solver returns a table that meets its own durations; what separates the tables on the board is how they
behave when dispatches overlap (shared L2 / DRAM) and when they run longer than planned (warm-profile vs walker
gap, run-to-run variation). `rank_key` re-times a table with the walker's semantics (memctn_sched.retime: per-core
order, time-gated job roots, work-conserving chains, previous instance before the next, drop-doomed shedding)
and returns (missed-or-dropped periodic instances, worst lateness as a fraction of the window): the key
metaheuristics.mem_key already uses inside heft_edf, here usable for any solver's result.

- With a memctn parameter file (XPURT_MEMCTN / workload.memctn_params) the re-timing includes contention and the
  file's tail allowances.
- Without one, a contention-free model is used (every dispatch at its own duration), and every dispatch runs at
  `stress` x its planned duration: the ranking then rewards slack where the deadlines are. 1.2 is the median
  measured / warm-profile ratio of the K3 walker (1.0-1.36 per network, docs/memctn_aot.md).
"""
from __future__ import annotations

import os

import numpy as np

DEFAULT_STRESS = 1.2


def null_params(workload) -> dict:
    """A memctn parameter file with no contention: zero sensitivity everywhere, one cluster per machine. The
    machine map is built from the workload's own machine types, so any platform works."""
    bases, nxt = {}, 0
    counts: dict[str, int] = {}
    for m in workload.machines:
        t, _, i = m.partition("#")
        counts[t] = max(counts.get(t, 0), int(i or 0) + 1)
    for t, n in counts.items():
        bases[t] = [nxt, t]
        nxt += n
    kinds = list(counts)
    return {"kinds": kinds, "machines": bases, "kappa": 1e6, "rho": {k: 0.0 for k in kinds},
            "pi": {}, "mu": {}, "bytes": {}, "cluster_size": 1, "tail_default": 1.0}


def context(workload, stress: float | None = None):
    """A DecoderContext with a MemContext attached (the workload's memctn file, or the contention-free one)."""
    from memctn import MemModel
    from memctn_sched import MemContext
    from schedule_decoder import DecoderContext
    ctx = DecoderContext(workload)
    if ctx.mem is None:
        P = null_params(workload)
        P["tail_default"] = float(stress if stress is not None else DEFAULT_STRESS)
        ctx.mem = MemContext(MemModel(P), ctx.ops, ctx.combos, ctx.dur,
                             list(getattr(workload, "job_names", []) or []))
        jid = [getattr(op, "job_id", None) for op in ctx.ops]
        ctx.mem_root = np.array([not any(jid[p] == jid[i] for p in ctx.pred[i]) for i in range(ctx.n)])
    elif stress is not None:
        ctx.mem.model.P.setdefault("tail_default", float(stress))
    return ctx


def rank_key(workload, t, alpha, stress: float | None = None) -> tuple[int, float]:
    """(missed-or-dropped periodic instances over two hyperperiods, worst lateness / window) of (t, alpha)."""
    from metaheuristics import mem_key
    ctx = context(workload, stress)
    return mem_key(ctx, np.asarray(t, dtype=float), np.asarray(alpha))


def stress_from_env(default: float | None = None) -> float | None:
    v = os.environ.get("XPURT_RANK_STRESS")
    return float(v) if v else default
