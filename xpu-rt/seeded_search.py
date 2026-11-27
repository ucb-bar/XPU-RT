"""Seeded search: let the pickers and CP-SAT start from static partitions.

The `auto` candidate set (greedy variants, HEFT, HEFT-EDF) and CP-SAT search the
full op-level placement space, but nothing makes them visit the simple corner
of it where every network stays on one unit. On the hybrid-SoC study (tracker
C376) they returned schedules with more misses than a pinned whole-network
partition that lies inside their own search space: the pickers are greedy, and
CP-SAT, given a hint that misses deadlines, drops it and starts cold.

This module adds two kinds of seed to a search:

  * a mask -- for every operation, the combinations it may use (a static
    partition is one combination per operation). Each picker is run on the
    workload restricted to the mask; the schedule is valid for the full
    workload because the durations it uses are unchanged.
  * a schedule -- an existing (t, alpha), e.g. one an outer loop already
    refined, scored as is.

All candidates (the pickers on the full workload, the pickers under every mask,
the given schedules) are scored with one caller-supplied function, lower is
better; the best is returned. If its score says it still misses, CP-SAT is run
with the best *deadline-feasible-looking* candidate as its warm start, so a
seed that the pickers could not improve at least becomes CP-SAT's incumbent.
The result is never worse than the best seed under the caller's score.
"""

from __future__ import annotations

import contextlib
import io
from typing import Callable, Iterable, Sequence

import numpy as np

from workload import Operation, Workload


def restrict_workload(workload: Workload, allowed: Sequence[Iterable[int]]) -> Workload:
    """Copy of `workload` in which operation i may only use the combinations in
    allowed[i] (others get +inf). Operation objects are new; predecessors are
    re-linked to the copies, so the copy can be scheduled independently."""
    ops = workload.operations
    pos = {id(o): i for i, o in enumerate(ops)}
    new = []
    for i, o in enumerate(ops):
        keep = set(int(c) for c in allowed[i])
        pt = [float(d) if c in keep else float("inf") for c, d in enumerate(o.processing_times)]
        if not any(np.isfinite(pt)):
            raise ValueError(f"mask leaves operation {i} ({o.operation_name}) with no combination")
        new.append(Operation(processing_times=pt, predecessors=None, operation_id=o.operation_id,
                             operation_name=o.operation_name, job_id=o.job_id,
                             min_start_t=o.min_start_t, max_end_t=o.max_end_t))
    for i, o in enumerate(ops):
        new[i].predecessors = [new[pos[id(p)]] for p in o.predecessors if id(p) in pos]
        new[i].predecessor = new[i].predecessors[0] if new[i].predecessors else None
    return Workload(new, workload.machines, workload.get_transfer_times(),
                    job_names=getattr(workload, "job_names", None),
                    machine_combinations=workload.get_machine_combinations())


def partition_mask(group_of_op: Sequence, combo_of_group: dict) -> list[list[int]]:
    """Mask for a static partition: operation i belongs to group group_of_op[i]
    (e.g. its network instance's network) and may only use combo_of_group[g]."""
    return [[int(combo_of_group[g])] for g in group_of_op]


def _quiet(fn, *a, **k):
    with contextlib.redirect_stdout(io.StringIO()):
        return fn(*a, **k)


def seeded_schedule(workload: Workload, pickers: dict, score: Callable,
                    masks: Sequence = (), schedules: Sequence = (),
                    cpsat_time_limit: float = 0.0, cpsat_workers: int = 3,
                    misses: Callable = None):
    """Best schedule over the pickers, the pickers under each mask, and the
    given schedules, then CP-SAT warm-started from the best if it misses.

    pickers:  {name: fn(workload) -> (t, alpha)}
    score:    fn(t, alpha) -> comparable (lower is better); None = invalid
    masks:    sequence of (label, allowed) with allowed[i] the combos op i may use
    schedules: sequence of (label, (t, alpha))
    misses:   fn(score_value) -> bool, whether a candidate still misses
              (default: the first element of the score is > 0)
    Returns (t, alpha, info) with info = {"label", "score", "tried"}.
    """
    misses = misses or (lambda s: s[0] > 0)
    best = None
    tried = []

    def consider(label, t, alpha):
        nonlocal best
        t = np.asarray(t, float)
        alpha = np.asarray(alpha)
        s = score(t, alpha)
        tried.append((label, s))
        if s is not None and (best is None or s < best[0]):
            best = (s, label, t, alpha)

    for name, fn in pickers.items():
        try:
            t, a = _quiet(fn, workload)
        except Exception:  # noqa: BLE001 -- a picker that fails is just not a candidate
            continue
        consider(name, t, a)
    for mlabel, allowed in masks:
        wl = restrict_workload(workload, allowed)
        for name, fn in pickers.items():
            try:
                t, a = _quiet(fn, wl)
            except Exception:  # noqa: BLE001
                continue
            consider(f"{mlabel}/{name}", t, a)
    for slabel, (t, a) in schedules:
        consider(slabel, t, a)

    if cpsat_time_limit > 0 and (best is None or misses(best[0])):
        import cpsat_scheduler as CS
        hint = None if best is None else (best[2], best[3])
        try:
            t, a = _quiet(CS.cpsat_schedule, workload, time_limit=cpsat_time_limit,
                          restrict_to_nonperiodic=False, workers=cpsat_workers, warm_start=hint)
            consider("cpsat(seeded)", t, a)
        except Exception:  # noqa: BLE001 -- infeasible / no ortools: keep the best seed
            tried.append(("cpsat(seeded)", None))
    if best is None:
        return None, None, {"label": None, "score": None, "tried": tried}
    return best[2], best[3], {"label": best[1], "score": best[0], "tried": tried}
