#!/usr/bin/env python3
"""Tests of the pairwise co-run factor replay (xpu-rt/pair_factors.py, opt-in XPURT_PAIR_FACTORS, K1 only): a job is
slowed by the measured factor of a co-runner that overlaps it on the same cluster, the replay reports it late, and a
non-K1 machine is refused.

    pytest xpu-rt/tests/test_pair_factors.py
"""
from __future__ import annotations

import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import pair_factors as pf  # noqa: E402

SPEC = {"hyperperiod_ms": 40.0, "edges": [],
        "networks": {"a": {"period": 20.0, "window_duration": 20.0}, "b": {"period": 40.0, "window_duration": 40.0}}}
TABLE = {"a": {"same": {"b": {"factor": 1.5, "factor_p50": 1.4}}, "other": {}}}


def _disp(b_target):
    return {"a0_dispatch_0": {"job_name": "a0", "hardware_target": "CPU_P#0", "start_time": 0.0, "duration": 14.0,
                              "release_us": 0},
            "a1_dispatch_0": {"job_name": "a1", "hardware_target": "CPU_P#0", "start_time": 20.0, "duration": 14.0,
                              "release_us": 20000},
            "b0_dispatch_0": {"job_name": "b0", "hardware_target": b_target, "start_time": 0.0, "duration": 18.0,
                              "release_us": 0}}


def test_same_cluster_co_runner_inflates_and_reports_late():
    r = pf.check(_disp("CPU_P#1"), SPEC, TABLE, cap=0.91, stu_margin_ms=0.0)
    # a0 (14 ms) runs beside b0 on cluster 0: 14 x 1.5 = 21 > its 20 ms window; a1 runs alone
    assert not r["ok"] and r["n_late"] == 1 and r["late"][0]["job"] == "a0"
    assert r["late"][0]["factor"] == 1.5 and r["late"][0]["pairs"] == (["b"], [])
    assert r["inflated"] == {"a x1.500 (b | -)": 1}


def test_other_cluster_co_runner_is_not_inflated():
    r = pf.check(_disp("CPU_E#0"), SPEC, TABLE, cap=0.91, stu_margin_ms=0.0)
    assert r["ok"] and r["n_late"] == 0 and not r["inflated"]


def test_non_k1_machine_is_refused():
    with pytest.raises(ValueError):
        pf.check(_disp("CPU_E#5"), SPEC, TABLE)
