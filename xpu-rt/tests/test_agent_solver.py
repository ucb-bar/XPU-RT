#!/usr/bin/env python3
"""Tests of the agent solver's non-LLM parts (xpu-rt/agent_solver.py): reply parsing, selectors, proposal validation,
the structure-fixed CP-SAT subsolve and the checker, on a two-network toy workload (no Claude call is made).

    pytest xpu-rt/tests/test_agent_solver.py
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import agent_solver as A  # noqa: E402
from workload import Operation, Workload  # noqa: E402

MACH = ["CPU_P#0", "CPU_P#1", "CPU_E#0", "CPU_E#1"]
COMBOS = [["CPU_P#0"], ["CPU_P#1"], ["CPU_P#0", "CPU_P#1"], ["CPU_E#0"], ["CPU_E#1"], ["CPU_E#0", "CPU_E#1"]]


def toy():
    """'per' (period 10, 4 instances, 1 group: 6 ms on one hart, 4 on a pair) and 'long' (1 instance, 3 groups of
    8 ms on one hart / 5 on a pair) over a 40 ms hyperperiod"""
    ops, names = [], []
    for k in range(4):
        ops.append(Operation([6, 6, 4, 6, 6, 4], operation_name=f"per{k}_dispatch_0", job_id=len(names),
                             min_start_t=10.0 * k, max_end_t=10.0 * k + 10.0))
        names.append(f"per{k}")
    prev = None
    for g in range(3):
        op = Operation([8, 8, 5, 8, 8, 5], predecessors=[prev] if prev else None, operation_name=f"long0_dispatch_{g}",
                       job_id=len(names), min_start_t=0.0, max_end_t=40.0)
        ops.append(op)
        prev = op
    names.append("long0")
    tt = np.full((4, 4), 0.3)
    tt[:2, :2] = 0.015
    tt[2:, 2:] = 0.015
    np.fill_diagonal(tt, 0.0)
    w = Workload(ops, MACH, tt, job_names=names, machine_combinations=COMBOS)
    spec = {"hyperperiod_ms": 40.0, "networks": {"per": {"period": 10.0, "window_duration": 10.0, "num_instances": 4},
                                                 "long": {"period": 40.0, "window_duration": 40.0, "num_instances": 1}},
            "edges": [], "hardware": {"util_cap": {"cpu_p": 0.91, "cpu_e": 0.91}}}
    return A.Problem(w, spec)


def test_parse_and_selectors():
    assert A.parse_proposal('x\n```json\n{"a": 1}\n```\n```json\n{"b": 2}\n```')["b"] == 2
    assert A.parse_proposal('blah {"give_up": true} end')["give_up"] is True
    with pytest.raises(ValueError):
        A.parse_proposal("no json here")
    assert A._sel("all", 4, "x") == [0, 1, 2, 3]
    assert A._sel("1-2", 4, "x") == [1, 2]
    assert A._sel("odd", 5, "x") == [1, 3]
    assert A._sel({"every": 3, "offset": 1}, 7, "x") == [1, 4]
    assert A._sel([0, "2-3"], 4, "x") == [0, 2, 3]


def test_problem_and_validate():
    P = toy()
    assert P.teams == ["0", "1", "01", "2", "3", "23"]
    assert P.cap_m == [0.91] * 4 and P.H_declared and not P.aperiodic
    assert list(P.by_net) == ["per", "long"] and len(P.jobs["long0"]["ops"]) == 3
    al, win, errs, warns = A.validate(P, {"assign": [{"net": "per", "cycle": ["0", "1"]},
                                                    {"net": "long", "groups": "0-1", "team": "23"},
                                                    {"net": "long", "groups": 2, "choice": ["2", "3"],
                                                     "rel_window": [20, None]}]})
    assert not errs and not warns
    assert [al[P.jobs[f"per{k}"]["ops"][0]] for k in range(4)] == [[0], [1], [0], [1]]
    i2 = P.jobs["long0"]["ops"][2]
    assert al[i2] == [3, 4] and win[i2] == [20000, None]
    _, _, errs, _ = A.validate(P, {"assign": [{"net": "nope", "team": "0"}, {"net": "per", "team": "0123"}]})
    assert len(errs) == 2
    _, _, errs, warns = A.validate(P, {"assign": [{"net": "per", "team": "01"}]})
    assert not errs and any("not assigned" in w for w in warns)


def test_subsolve_and_check():
    from cpsat_scheduler import cpsat_available
    if cpsat_available() is None:
        pytest.skip("no ortools interpreter")
    P = toy()
    al, win, errs, _ = A.validate(P, {"assign": [{"net": "per", "team": "01"}, {"net": "long", "team": "23"}]})
    sub = A.subsolve(P, al, win, time_limit=5)
    assert sub["status"] == "OPTIMAL" and sub["objective"] == 0
    t = np.asarray(sub["start"]) / 1000.0
    chk = A.check(P, t, sub["combo"])
    assert chk["ok"] and chk["planned_misses"] == 0 and chk["n_dispatches"] == 7
    # an overloaded structure: everything on hart 0 (16 + 24 ms > 0.91 x 40) is reported, not raised
    al, win, _, _ = A.validate(P, {"assign": [{"net": "per", "team": "0"}, {"net": "long", "team": "0"}]})
    sub = A.subsolve(P, al, win, time_limit=5)
    chk = A.check(P, np.asarray(sub["start"]) / 1000.0, sub["combo"])
    assert not chk["ok"] and chk["over_ms"] and chk["score"] > 0
    assert "m0 busy" in A.gantt_text(P, np.asarray(sub["start"]) / 1000.0, sub["combo"])


def test_aperiodic_makespan():
    """no hyperperiod, no deadlines (a makespan workload): the subsolve minimises the makespan under the structure"""
    from cpsat_scheduler import cpsat_available
    if cpsat_available() is None:
        pytest.skip("no ortools interpreter")
    ops, prev = [], None
    for g in range(3):
        op = Operation([8, 8, 5, 8, 8, 5], predecessors=[prev] if prev else None, operation_name=f"net0_dispatch_{g}",
                       job_id=0)
        ops.append(op)
        prev = op
    ops.append(Operation([6, 6, 4, 6, 6, 4], operation_name="aux0_dispatch_0", job_id=1))
    w = Workload(ops, MACH, np.zeros((4, 4)), job_names=["net0", "aux0"], machine_combinations=COMBOS)
    P = A.Problem(w, {"networks": {"net": {}, "aux": {}}, "edges": []})
    assert not P.H_declared and len(P.aperiodic) == 2 and P.cap_m == [1.0] * 4
    al, win, errs, _ = A.validate(P, {"assign": [{"net": "net", "team": "01"}, {"net": "aux", "team": "23"}]})
    sub = A.subsolve(P, al, win, time_limit=5)
    chk = A.check(P, np.asarray(sub["start"]) / 1000.0, sub["combo"])
    assert chk["ok"] and abs(chk["makespan_aperiodic"] - 15.0) < 1e-6


def test_generic_naming():
    """XPURT_AGENT_NAMING=generic (hw-suite H9 d): kind letter + core indices, per-machine accounting with an HTP lane"""
    mach = ["CPU_P#0", "CPU_P#1", "CPU_E#0", "HTP#0"]
    combos = [["CPU_P#0"], ["CPU_P#1"], ["CPU_P#0", "CPU_P#1"], ["CPU_E#0"], ["HTP#0"]]
    ops = [Operation([6, 6, 4, 7, 2], operation_name=f"per{k}_dispatch_0", job_id=k, min_start_t=10.0 * k,
                     max_end_t=10.0 * k + 10.0) for k in range(4)]
    w = Workload(ops, mach, np.zeros((4, 4)), job_names=[f"per{k}" for k in range(4)], machine_combinations=combos)
    spec = {"hyperperiod_ms": 40.0, "networks": {"per": {"period": 10.0, "window_duration": 10.0, "num_instances": 4}},
            "edges": []}
    os.environ["XPURT_AGENT_KINDS"] = "CPU_P=X,CPU_E=A"
    os.environ["XPURT_AGENT_NAMING"] = "generic"
    try:
        P = A.Problem(w, spec)
        txt = P.serialise()
    finally:
        del os.environ["XPURT_AGENT_KINDS"], os.environ["XPURT_AGENT_NAMING"]
    assert P.naming == "generic" and P.teams == ["X0", "X1", "X01", "A0", "H0"]
    assert "CPU_P: X0=CPU_P#0 X1=CPU_P#1; CPU_E: A0=CPU_E#0; HTP: H0=HTP#0" in txt
    al, win, errs, _ = A.validate(P, {"assign": [{"net": "per", "cycle": ["H0", "X01"]}]})
    assert not errs
    chk = A.check(P, np.array([0.0, 10.0, 20.0, 30.0]), [4, 2, 4, 2])
    assert chk["ok"] and set(chk["util"]) == {0, 1, 2, 3} and abs(chk["util"][3] - 0.1) < 1e-9
    assert "H0 busy 4 ms" in A.gantt_text(P, np.array([0.0, 10.0, 20.0, 30.0]), [4, 2, 4, 2])
    P2 = A.Problem(w, spec)                       # default naming: machine numbers in the workload's order
    assert P2.naming == "numbers" and P2.teams == ["0", "1", "01", "2", "3"]


def test_multi_rate_edge_uses_workload_precedence():
    """an edge between networks of different rates is checked against the producer the workload gives each consumer
    (workload_factory: the newest producer instance closed when the consumer opens), not instance k - lag"""
    ops, names = [], []
    slow = []
    for k in range(2):                                    # 'slow': period 20, 2 instances
        op = Operation([5, 5, 3, 5, 5, 3], operation_name=f"slow{k}_dispatch_0", job_id=len(names),
                       min_start_t=20.0 * k, max_end_t=20.0 * k + 20.0)
        ops.append(op)
        slow.append(op)
        names.append(f"slow{k}")
    for k in range(4):                                    # 'fast': period 10; fast2 / fast3 wait for slow0
        ops.append(Operation([2, 2, 1, 2, 2, 1], predecessors=[slow[0]] if k >= 2 else None,
                             operation_name=f"fast{k}_dispatch_0", job_id=len(names),
                             min_start_t=10.0 * k, max_end_t=10.0 * k + 10.0))
        names.append(f"fast{k}")
    w = Workload(ops, MACH, np.zeros((4, 4)), job_names=names, machine_combinations=COMBOS)
    spec = {"hyperperiod_ms": 40.0, "edges": [{"from": "slow", "to": "fast"}],
            "networks": {"slow": {"period": 20.0, "window_duration": 20.0, "num_instances": 2},
                         "fast": {"period": 10.0, "window_duration": 10.0, "num_instances": 4}}}
    P = A.Problem(w, spec)
    assert "Edges between different rates (slow -> fast)" in P.serialise()
    t = np.array([0.0, 20.0, 0.0, 10.0, 20.0, 30.0])     # slow0 on m0, slow1 on m1, fast on m2
    combo = [0, 1, 3, 3, 3, 3]
    chk = A.check(P, t, combo)
    assert chk["ok"] and not chk["violations"]
    t2 = t.copy()
    t2[0] = 16.0                                          # slow0 now ends at 21 > fast2's start 20
    chk = A.check(P, t2, combo)
    assert chk["violations"] == ["edge slow0 -> fast2: starts 20.00 before the producer ends"]
