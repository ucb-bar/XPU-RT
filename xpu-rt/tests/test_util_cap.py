#!/usr/bin/env python3
"""Tests of the per-device utilisation cap (xpu-rt/util_cap.py).

Cap resolution (off by default for every target; spec and CLI overrides), per-machine utilisation of a schedule (core
groups occupy every machine), the over-cap test at the boundary, and ladder steps (rate, drop, lower-rung rename).

    pytest xpu-rt/tests/test_util_cap.py
"""
from __future__ import annotations

import os
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))

import util_cap as uc  # noqa: E402


# ----------------------------------------------------------------------------------------------------- unit
def test_resolve_caps_defaults_and_overrides():
    vq = {"hardware": {"profile": {"target": "qcs8275"}}}
    k3 = {"hardware": {"profile": {"target": "spacemit_x60"}}}
    assert uc.resolve_caps(vq) is None and uc.resolve_caps(k3) is None   # default: no cap on any target
    assert uc.resolve_caps(vq, uc.parse_cli("off")) is None
    assert uc.resolve_caps(vq, uc.parse_cli("htp=0.8"))["htp"] == 0.8
    assert uc.resolve_caps(vq, uc.parse_cli("htp=0.8"))["gpu"] == 0.91
    assert uc.resolve_caps(k3, uc.parse_cli("0.85")) == {k: 0.85 for k in uc.DEFAULT_CAPS}
    s = {"hardware": {"profile": {"target": "qcs8275"}, "util_cap": {"gpu": 0.7}}}
    assert uc.resolve_caps(s) == {"htp": 0.91, "gpu": 0.7, "cpu_p": 0.91, "cpu_e": 0.91}
    assert uc.resolve_caps({"hardware": {"util_cap": 0.8}}) == {k: 0.8 for k in uc.DEFAULT_CAPS}
    assert uc.resolve_caps(s, uc.parse_cli("off")) is None
    s["hardware"]["util_cap"] = False
    assert uc.resolve_caps(s) is None


def test_schedule_util_and_over_cap():
    D = {"a": {"hardware_target": "HTP#0", "duration": 45.5},
         "b": {"hardware_target": "HTP#0", "duration": 45.5},
         "c": {"hardware_target": "GPU#0+CPU_P#0+CPU_P#1", "duration": 20.0},
         "d": {"hardware_target": "CPU_P#0", "duration": 10.0}}
    u = uc.schedule_util(D, 100.0)
    assert u == {"CPU_P#0": 0.3, "CPU_P#1": 0.2, "GPU#0": 0.2, "HTP#0": 0.91}
    caps = dict(uc.DEFAULT_CAPS)
    assert uc.over_cap(u, caps) == []                                     # exactly at the cap: within
    u["HTP#0"] = 0.9117
    assert uc.over_cap(u, caps) == [("HTP#0", 0.9117, 0.91)]
    assert uc.over_cap({"FOO#0": 2.0}, caps) == []                        # kinds without a cap are not checked


def test_planned_misses_reads_job_release():
    """only a job's first dispatch carries release_us; interior groups (None) and jobs without one (released by a frame
    edge) take the job's earliest release_us, else instance x period, never 0"""
    spec = {"networks": {"a": {"period": 10.0, "window_duration": 10.0}, "b": {"period": 20.0, "window_duration": 20.0}}}
    D = [{"job_name": "a1", "start_time": 10.0, "duration": 4.0, "release_us": 10000},
         {"job_name": "a1", "start_time": 14.0, "duration": 4.0, "release_us": None},     # interior group, in window
         {"job_name": "b1", "start_time": 30.0, "duration": 5.0},                          # no release: 1 x 20
         {"job_name": "a2", "start_time": 25.0, "duration": 6.0, "release_us": 20000}]     # ends 31 > 30: late
    assert uc.planned_misses(D, spec) == 1


def test_apply_step_rate_drop_rename():
    S = {"hyperperiod_ms": 200.0,
         "networks": {"da2": {"id": 0, "dispatch_deps_path": "/g/vmfb/da2/qcs8275/xrt/da2.int8/da2.int8_dispatch_graph.json"},
                      "clip": {"id": 1, "identifier": "clip",
                               "dispatch_deps_path": "/g/vmfb/clip/qcs8275/xrt/clip.int8/clip.int8_dispatch_graph.json"},
                      "vipl": {"id": 2}, "sup": {"id": 3, "period": 100.0, "window_duration": 100.0, "num_instances": 2},
                      "stu": {"id": 4, "period": 20.0}},
         "edges": [{"from": "da2", "to": "vipl"}, {"from": "clip", "to": "vipl"}],
         "scheduler": {"fidelity_ladder": [{"name": "x"}]}}
    A = uc.apply_step(S, {"name": "sup 5 Hz", "networks": {"sup": {"period": 200.0}}})
    assert A["networks"]["sup"] == {"id": 3, "period": 200.0, "window_duration": 200.0, "num_instances": 1}
    assert "fidelity_ladder" not in A["scheduler"] and S["networks"]["sup"]["num_instances"] == 2   # input unchanged
    B = uc.apply_step(S, {"networks": {"sup": None}})
    assert list(B["networks"]) == ["da2", "clip", "vipl", "stu"] and B["networks"]["stu"]["id"] == 3
    C = uc.apply_step(S, {"networks": {"clip": {"as": "clip160"}}})
    assert list(C["networks"]) == ["da2", "clip160", "vipl", "sup", "stu"]
    assert C["networks"]["clip160"]["identifier"] == "clip160"
    assert C["networks"]["clip160"]["dispatch_deps_path"] == \
        "/g/vmfb/clip160/qcs8275/xrt/clip160.int8/clip160.int8_dispatch_graph.json"
    assert {"from": "clip160", "to": "vipl"} in C["edges"] and {"from": "clip", "to": "vipl"} not in C["edges"]
    with pytest.raises(ValueError):
        uc.apply_step(S, {"networks": {"nope": None}})


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
