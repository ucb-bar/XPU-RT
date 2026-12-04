#!/usr/bin/env python3
"""Smoke test of the rule-based structure solver (xpu-rt/heur_solver.py, preliminary) on the agent solver's toy
workload: `heur` returns a table that passes the agent solver's checker, and the same input gives the same table.

    pytest xpu-rt/tests/test_heur_solver.py
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import agent_solver as A  # noqa: E402
import heur_solver as H  # noqa: E402
from test_agent_solver import toy  # noqa: E402


def test_heur_toy_passes_and_is_deterministic(monkeypatch):
    from cpsat_scheduler import cpsat_available
    if cpsat_available() is None:
        pytest.skip("no ortools interpreter")
    monkeypatch.setenv("XPURT_HEUR_BATCH", "1")
    runs = []
    for _ in range(2):
        P = toy()
        t, alpha = H.make_solver("heur", spec=P.spec, spec_path="toy.json")(P.w)
        combo = list(np.argmax(alpha, axis=1))
        chk = A.check(A.Problem(P.w, P.spec), t, combo)
        assert chk["ok"], chk["violations"] + [str(x) for x in chk["late"]]
        runs.append((np.round(np.asarray(t), 6).tolist(), [int(k) for k in combo]))
    assert runs[0] == runs[1]
