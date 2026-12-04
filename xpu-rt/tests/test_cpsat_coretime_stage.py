"""hw-suite H12 (a): opt-in CP-SAT stage 3 (XPURT_CPSAT_CORETIME=1) and fixed stage budgets (XPURT_CPSAT_STAGE_SPLIT).

Stage 3 holds cmax and the stage-2 slack values and minimises the core time sum_i width x duration. Every stage after
the first keeps the incoming plan unless it strictly improves its own objective. The default payload is unchanged.
"""
from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from workload import Operation, Workload  # noqa: E402
from workload_factory import build_machine_combinations  # noqa: E402
from schedule_decoder import DecoderContext  # noqa: E402
from cpsat_scheduler import LAST_SOLVE, build_payload, cpsat_available, cpsat_schedule  # noqa: E402

INF = float("inf")


def _two_harts(ops_spec):
    """(name, w1 duration, w2 duration, min_start, max_end); combos [#0], [#0,#1], [#1] (w1 on either core)."""
    machines, combos = build_machine_combinations({"CPU_P": 2})
    ops = [Operation(processing_times=[d1, d2, d1], operation_id=n, min_start_t=ms, max_end_t=me)
           for n, d1, d2, ms, me in ops_spec]
    return Workload(operations=ops, machines=machines,
                    transfer_times=np.zeros((len(machines), len(machines))), machine_combinations=combos)


def _skip():
    if cpsat_available() is None:
        import pytest
        pytest.skip("no interpreter with ortools (set XPURT_CPSAT_PYTHON)")


def _x2env(monkeypatch, coretime=True):
    monkeypatch.setenv("XPURT_CPSAT_OBJECTIVE", "slack_lex")
    monkeypatch.setenv("XPURT_CPSAT_SLACK_UNIT", "abs")
    monkeypatch.setenv("XPURT_CPSAT_MAKESPAN_TOL", "0")
    monkeypatch.setenv("XPURT_CPSAT_STAGE_SPLIT", "0.5,0.25,0.25")
    if coretime:
        monkeypatch.setenv("XPURT_CPSAT_CORETIME", "1")
    else:
        monkeypatch.delenv("XPURT_CPSAT_CORETIME", raising=False)


def _width(alpha, i):
    return 2 if int(np.argmax(alpha[i])) == 1 else 1


def test_default_payload_has_no_new_keys(monkeypatch):
    for k in ("XPURT_CPSAT_CORETIME", "XPURT_CPSAT_STAGE_SPLIT", "XPURT_CPSAT_OBJECTIVE",
              "XPURT_CPSAT_MAKESPAN_TOL", "XPURT_CPSAT_SLACK_UNIT", "XPURT_CPSAT_GUARD"):
        monkeypatch.delenv(k, raising=False)
    w = _two_harts([("p", 4.0, 4.0, 0.0, 10.0)])
    m = build_payload(DecoderContext(w), time_limit=5.0, workers=1)
    assert "coretime" not in m and "stage_split" not in m
    assert (m["objective_mode"], m["makespan_tol"], m["slack_unit"], m["guard"]) == ("makespan", 0.0, "norm", 1.0)
    monkeypatch.setenv("XPURT_CPSAT_CORETIME", "0")
    assert "coretime" not in build_payload(DecoderContext(w), time_limit=5.0, workers=1)
    monkeypatch.setenv("XPURT_CPSAT_CORETIME", "1")
    monkeypatch.setenv("XPURT_CPSAT_STAGE_SPLIT", "0.5,0.25,0.25")
    m = build_payload(DecoderContext(w), time_limit=5.0, workers=1)
    assert m["coretime"] == 1 and m["stage_split"] == [0.5, 0.25, 0.25]


def test_coretime_prefers_width1_when_it_costs_no_slack(monkeypatch):
    _skip()
    # p: width 1 takes 4 ms (4 core-ms), width 2 also 4 ms (8 core-ms): same end, same slack. Stage 3 must pick
    # width 1 (the hint / stages 1-2 are indifferent between the two).
    _x2env(monkeypatch)
    w = _two_harts([("p", 4.0, 4.0, 0.0, 10.0)])
    t, alpha = cpsat_schedule(w, time_limit=8.0, workers=1)
    assert _width(alpha, 0) == 1, alpha
    st = LAST_SOLVE["stages"]
    assert [s["stage"] for s in st] == ["makespan", "slack_min", "slack_sum", "coretime"]
    assert st[-1]["coretime"] == 4000
    assert st[-1]["slack_abs_min"] == st[-2]["slack_abs_min"]
    assert LAST_SOLVE["stage3_check"]["stage3_misses"] <= LAST_SOLVE["stage3_check"]["stage2_misses"]


def test_coretime_never_trades_slack(monkeypatch):
    _skip()
    # p: width 1 6 ms (6 core-ms), width 2 3.5 ms (7 core-ms). Width 2 ends at 3.5 (slack 6.5), width 1 at 6
    # (slack 4): stage 2 takes width 2 and stage 3 may not give the slack back for the cheaper width 1.
    _x2env(monkeypatch)
    w = _two_harts([("p", 6.0, 3.5, 0.0, 10.0)])
    t, alpha = cpsat_schedule(w, time_limit=8.0, workers=1)
    assert _width(alpha, 0) == 2 and abs(t[0]) < 1e-9
    st = LAST_SOLVE["stages"]
    assert st[-1]["stage"] == "coretime" and st[-1]["result"] == "kept"
    assert st[-1]["slack_abs_min"] == 6500


def test_coretime_moves_non_critical_work_to_width1(monkeypatch):
    _skip()
    # Two independent periodic ops on 2 harts. a: window [0, 4]: width 2 (3 ms) or width 1 (4 ms). b: window
    # [0, 40]: width 2 (5 ms) or width 1 (8 ms). The slack stages hold min(slack) and sum(slack) of a plan; stage 3
    # then minimises core time at no loss of either. Whatever stages 1-2 kept, the final plan must not have more
    # core time, less min slack or less slack sum than the stage-2 plan, and no window miss.
    _x2env(monkeypatch)
    w = _two_harts([("a", 4.0, 3.0, 0.0, 4.0), ("b", 8.0, 5.0, 0.0, 40.0)])
    t, alpha = cpsat_schedule(w, time_limit=8.0, workers=1)
    st = LAST_SOLVE["stages"]
    s2, s3 = st[-2], st[-1]
    assert s3["coretime"] <= s3["coretime_before"]
    assert s3["slack_abs_min"] >= s2["slack_abs_min"] and s3["slack_sum"] >= s2["slack_sum"] - 1e-9
    assert LAST_SOLVE["stage3_check"]["stage3_misses"] == 0


def test_x2s_has_no_stage3_and_records_results(monkeypatch):
    _skip()
    _x2env(monkeypatch, coretime=False)
    w = _two_harts([("q", 2.0, 2.0, 0.0, 4.0), ("r", 2.0, 2.0, 0.0, 40.0)])
    cpsat_schedule(w, time_limit=8.0, workers=1)
    st = LAST_SOLVE["stages"]
    assert [s["stage"] for s in st] == ["makespan", "slack_min", "slack_sum"]
    assert all(s["result"] in ("improved", "kept") for s in st[1:])
    assert "stage3_check" not in LAST_SOLVE


def test_single_worker_is_deterministic(monkeypatch):
    _skip()
    _x2env(monkeypatch)
    w = _two_harts([("a", 4.0, 3.0, 0.0, 4.0), ("b", 8.0, 5.0, 0.0, 40.0), ("c", 2.0, 1.5, 1.0, 12.0)])
    t1, a1 = cpsat_schedule(w, time_limit=8.0, workers=1, random_seed=0)
    t2, a2 = cpsat_schedule(w, time_limit=8.0, workers=1, random_seed=0)
    assert np.array_equal(t1, t2) and np.array_equal(a1, a2)
