#!/usr/bin/env python3
"""Structure-fixed subsolves on a mixed periodic + aperiodic workload (agent / heur solvers): the subsolve's cmax is
XPU-RT's makespan definition (schedule_decoder.evaluate: the max end over the non-periodic ops with the caller's
restrict_to_nonperiodic, default True; over all ops when it is off), and a one-shot network whose job is named after
the network itself is accepted.

    pytest xpu-rt/tests/test_mixed_makespan.py
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import agent_solver as A  # noqa: E402
from workload import Operation, Workload  # noqa: E402

MACH = ["CPU_P#0", "CPU_P#1", "CPU_E#0", "CPU_E#1"]
COMBOS = [["CPU_P#0"], ["CPU_P#1"], ["CPU_P#0", "CPU_P#1"], ["CPU_E#0"], ["CPU_E#1"], ["CPU_E#0", "CPU_E#1"]]
SPEC = {"hyperperiod_ms": 40.0, "edges": [],
        "networks": {"per": {"period": 10.0, "window_duration": 10.0, "num_instances": 4},
                     "plan": {"id": 1}}}


def mixed():
    """'per' (period 10, 4 instances, 6 ms on one hart / 4 on a pair) and the one-shot 'plan' (job name 'plan', no
    deadline, 3 groups of 8 ms on one hart / 5 on a pair)"""
    ops, names = [], []
    for k in range(4):
        ops.append(Operation([6, 6, 4, 6, 6, 4], operation_name=f"per{k}_dispatch_0", job_id=len(names),
                             min_start_t=10.0 * k, max_end_t=10.0 * k + 10.0))
        names.append(f"per{k}")
    prev = None
    for g in range(3):
        op = Operation([8, 8, 5, 8, 8, 5], predecessors=[prev] if prev else None, operation_name=f"plan_dispatch_{g}",
                       job_id=len(names))
        ops.append(op)
        prev = op
    names.append("plan")
    return Workload(ops, MACH, np.zeros((4, 4)), job_names=names, machine_combinations=COMBOS)


def _sub(P, allowed, window):
    from cpsat_scheduler import build_payload, cpsat_available
    m = build_payload(P.ctx, time_limit=5, restrict_to_nonperiodic=P.restrict_to_nonperiodic, workers=1)
    m.update(allowed=allowed, window=window, H=int(round(P.H * A.SCALE)),
             job_last=[J["ops"][-1] for J in P.jobs.values()])
    with tempfile.TemporaryDirectory() as td:
        json.dump(m, open(os.path.join(td, "m.json"), "w"))
        subprocess.run([cpsat_available(), A._SUBSOLVE, os.path.join(td, "m.json"), os.path.join(td, "o.json")],
                       check=True, capture_output=True)
        return m, json.load(open(os.path.join(td, "o.json")))


@pytest.mark.parametrize("restrict", [True, False])
@pytest.mark.skip(reason="consolidation: tests the board-agnostic agent solver API (P.aperiodic, preview/solver-agent "
                         "2b7495f), which was not taken; the consolidated agent solver is the solver-sweep version")
def test_subsolve_cmax_is_the_scheduler_makespan(restrict):
    from cpsat_scheduler import cpsat_available
    from schedule_decoder import evaluate
    if cpsat_available() is None:
        pytest.skip("no ortools interpreter")
    P = A.Problem(mixed(), SPEC)
    assert P.jobs["plan"]["net"] == "plan" and P.aperiodic == ["plan"]
    P.restrict_to_nonperiodic = restrict
    al, win, errs, _ = A.validate(P, {"assign": [{"net": "plan", "team": "01"}, {"net": "per", "team": "23"}]})
    assert not errs
    m, o = _sub(P, al, win)
    assert m["restrict_to_nonperiodic"] is restrict and o["status"] == "OPTIMAL" and not o["late"]
    t, alpha = A.to_t_alpha(P, np.asarray(o["start"], float), o["combo"])
    obj = evaluate(P.ctx, t, alpha, restrict_to_nonperiodic=restrict)[0]
    assert abs(o["cmax"] / A.SCALE - obj) <= 1e-6
    # restricted: plan alone on the pair, 3 x 5 ms from 0; all ops: per3 (released at 30, 4 ms) ends last
    assert obj == pytest.approx(15.0) if restrict else obj >= 34.0


def test_make_solver_default_restricts():
    import heur_solver
    import inspect
    for mod in (A, heur_solver):
        assert inspect.signature(mod.make_solver).parameters["restrict_to_nonperiodic"].default is True
