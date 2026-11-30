"""CP-SAT slack objectives (XPURT_CPSAT_OBJECTIVE): lexicographic makespan, then periodic-instance slack."""
from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from workload import Operation, Workload  # noqa: E402
from workload_factory import build_machine_combinations  # noqa: E402
from cpsat_scheduler import LAST_SOLVE, cpsat_available, cpsat_schedule  # noqa: E402

INF = float("inf")


def _one_hart(ops_spec):
    """(name, duration, min_start, max_end) per op, all pinned to CPU_P#0."""
    machines, combos = build_machine_combinations({"CPU_P": 2})
    ops = [Operation(processing_times=[d, INF, INF], operation_id=n, min_start_t=ms, max_end_t=me)
           for n, d, ms, me in ops_spec]
    return Workload(operations=ops, machines=machines,
                    transfer_times=np.zeros((len(machines), len(machines))), machine_combinations=combos)


def _solve(monkeypatch, w, mode, tol="0", restrict=True):
    monkeypatch.setenv("XPURT_CPSAT_OBJECTIVE", mode)
    monkeypatch.setenv("XPURT_CPSAT_MAKESPAN_TOL", tol)
    t, _ = cpsat_schedule(w, time_limit=10.0, workers=1, restrict_to_nonperiodic=restrict)
    return t


def _skip():
    if cpsat_available() is None:
        import pytest
        pytest.skip("no interpreter with ortools (set XPURT_CPSAT_PYTHON)")


def test_slack_min_keeps_the_makespan_and_ends_the_instance_early(monkeypatch):
    _skip()
    # a: aperiodic, 10 ms. p: periodic, 2 ms, window [0, 20]. One hart: makespan 10 needs a first, so p runs in
    # [10, 18]; the slack objective must put it at 10 (slack 8 / 20).
    w = _one_hart([("a", 10.0, None, None), ("p", 2.0, 0.0, 20.0)])
    t = _solve(monkeypatch, w, "slack_min")
    assert abs(t[0] - 0.0) < 1e-6 and abs(t[1] - 10.0) < 1e-6, t
    st = LAST_SOLVE["stages"]
    assert [s["stage"] for s in st] == ["makespan", "slack_min"]
    assert st[-1]["cmax"] == 10000 and abs(st[-1]["slack_min"] - 0.4) < 1e-6


def test_makespan_tolerance_trades_makespan_for_slack(monkeypatch):
    _skip()
    # With 20 % makespan tolerance (cmax <= 12) p can run first: slack 18 / 20.
    w = _one_hart([("a", 10.0, None, None), ("p", 2.0, 0.0, 20.0)])
    t = _solve(monkeypatch, w, "slack_min", tol="0.2")
    assert abs(t[1] - 0.0) < 1e-6 and abs(t[0] - 2.0) < 1e-6, t
    assert abs(LAST_SOLVE["stages"][-1]["slack_min"] - 0.9) < 1e-6


def test_slack_lex_maximises_the_sum_after_the_min(monkeypatch):
    _skip()
    # Periodic only (cmax = all ends): q's window is short, r's long. Max-min forces q first; the sum stage then
    # starts r right after q rather than anywhere before its deadline.
    w = _one_hart([("q", 2.0, 0.0, 4.0), ("r", 2.0, 0.0, 40.0)])
    t = _solve(monkeypatch, w, "slack_lex", restrict=False)
    assert abs(t[0] - 0.0) < 1e-6 and abs(t[1] - 2.0) < 1e-6, t
    assert [s["stage"] for s in LAST_SOLVE["stages"]] == ["makespan", "slack_min", "slack_sum"]


def test_default_is_the_unchanged_makespan_solve(monkeypatch):
    _skip()
    monkeypatch.delenv("XPURT_CPSAT_OBJECTIVE", raising=False)
    w = _one_hart([("a", 10.0, None, None), ("p", 2.0, 0.0, 20.0)])
    cpsat_schedule(w, time_limit=10.0, workers=1)
    assert LAST_SOLVE["objective_mode"] == "makespan"
    assert [s["stage"] for s in LAST_SOLVE["stages"]] == ["makespan"]


def test_absolute_unit_objective_and_report(monkeypatch):
    _skip()
    # One hart, both periodic and released at 0: s (1 ms, window 4) and L (1 ms, window 100). Absolute max-min puts
    # s first (min(3, 98) = 3 ms against min(2, 99) = 2 ms); the report carries both units.
    w = _one_hart([("s", 1.0, 0.0, 4.0), ("L", 1.0, 0.0, 100.0)])
    monkeypatch.setenv("XPURT_CPSAT_SLACK_UNIT", "abs")
    t = _solve(monkeypatch, w, "slack_min", restrict=False)
    assert abs(t[0]) < 1e-6 and abs(t[1] - 1.0) < 1e-6, t
    st = LAST_SOLVE["stages"][-1]
    assert st["slack_abs_min"] == 3000 and abs(st["slack_min"] - 0.75) < 1e-6


def test_guard_band_separates_ops_on_a_core(monkeypatch):
    _skip()
    # Two 10 ms ops on one hart, guard 1.2: the second may start only after 1.2 x the first, so makespan is 22.
    w = _one_hart([("a", 10.0, None, None), ("b", 10.0, None, None)])
    monkeypatch.setenv("XPURT_CPSAT_GUARD", "1.2")
    t = _solve(monkeypatch, w, "makespan", restrict=False)
    lo, hi = sorted(t)
    assert abs(lo) < 1e-6 and abs(hi - 12.0) < 1e-6, t
