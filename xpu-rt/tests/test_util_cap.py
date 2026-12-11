#!/usr/bin/env python3
"""Tests of the per-device utilisation cap (xpu-rt/util_cap.py, Q566) and its scheduler / table integration.

Unit part: cap resolution (off by default for every target, spec and CLI overrides), per-machine utilisation of a
schedule (core groups occupy every machine), the over-cap test at the boundary, ladder steps (rate, drop, lower-rung
rename), and the single-kind lower bound from a device-model gen tree.
Integration part (VENTUNO device model, solver heft): a spec within the cap gives the same schedule bytes with the cap
on and off; a spec over the cap degrades to the first ladder step within it (a step whose NPU-only work alone exceeds
the cap is skipped unsolved), records the step, and `xw_vq_devices.py table` tables the derived spec with the
degraded node's walker model; a spec with no fitting step exits 3, leaves no schedule at its path and records the
steps tried beside the spec.

    pytest xpu-rt/tests/test_util_cap.py
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(HERE, ".."))

import util_cap as uc  # noqa: E402

VQD = os.path.join(REPO, "runtime", "walker", "tools", "xw_vq_devices.py")
SCHED = os.path.join(REPO, "scripts", "run_xpurt_schedule.py")


# ----------------------------------------------------------------------------------------------------- unit
def test_resolve_caps_defaults_and_overrides():
    vq = {"hardware": {"profile": {"target": "qcs8275"}}}
    k3 = {"hardware": {"profile": {"target": "spacemit_x60"}}}
    assert uc.resolve_caps(vq) is None                                   # default: no cap on any target (origin/main)
    assert uc.resolve_caps(k3) is None                                   # other targets: unchanged (no cap)
    assert uc.resolve_caps(vq, uc.parse_cli("off")) is None
    assert uc.resolve_caps(vq, uc.parse_cli("htp=0.8"))["htp"] == 0.8
    assert uc.resolve_caps(vq, uc.parse_cli("htp=0.8"))["gpu"] == 0.91
    assert uc.resolve_caps(k3, uc.parse_cli("0.85")) == {k: 0.85 for k in uc.DEFAULT_CAPS}
    s = {"hardware": {"profile": {"target": "qcs8275"}, "util_cap": {"gpu": 0.7}}}
    assert uc.resolve_caps(s) == {"htp": 0.91, "gpu": 0.7, "cpu_p": 0.91, "cpu_e": 0.91}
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


# ----------------------------------------------------------------------------------------------------- integration
PROFILE = {   # one NPU (H) for every network; the student also on the A78C (B), so it does not count in the NPU bound
    "stu": {"H": {"1": [1.0]}, "B": {"1": [3.0], "2": [2.0], "4": [1.5]}},
    "nav": {"H": {"1": [20.0, 30.0]}},
    "nav_lo": {"H": {"1": [10.0, 10.0]}},
    "sup": {"H": {"1": [44.0]}},
    "big": {"H": {"1": [190.0]}, "B": {"1": [190.0]}},
    "_src": {"test": "synthetic"},
}


def _workload(sup_period, ladder=None):
    W = {"hyperperiod_ms": 200.0,
         "scheduler": {"random_seed": 42, "use_profiled": True, "prune_periodic": False,
                       "restrict_makespan_to_nonperiodic": False, "machine_combination_mode": "shard",
                       "enable_impls": False, "enforce_same_processor_combinations": True},
         "networks": {"stu": {"id": 0, "period": 20.0, "window_duration": 20.0},
                      "nav": {"id": 1, "period": 100.0, "window_duration": 100.0},
                      "sup": {"id": 2, "period": sup_period, "window_duration": sup_period}},
         "edges": []}
    if ladder is not None:
        W["scheduler"]["fidelity_ladder"] = ladder
    return W


def _solve(tmp, name, W, *extra):
    gen = os.path.join(tmp, "gen")
    if not os.path.isdir(gen):
        json.dump(PROFILE, open(os.path.join(tmp, "prof.json"), "w"))
        subprocess.run([sys.executable, VQD, "gen", os.path.join(tmp, "prof.json"), "--out", gen], check=True,
                       capture_output=True)
    wl = os.path.join(tmp, f"wl_{name}.json")
    json.dump(W, open(wl, "w"))
    spec = os.path.join(tmp, f"spec_{name}.json")
    subprocess.run([sys.executable, VQD, "spec", wl, "--gen", gen, "--out", spec], check=True, capture_output=True)
    env = dict(os.environ, MPLBACKEND="Agg", XPURT_UNSUPPORTED_PENALTY_MS="100000")   # the VENTUNO solve settings
    env.setdefault("XPURT_CODEGEN_CONTRACT", os.path.join(REPO, "data", "k3_mmkopt", "contract_k3ir_mm.json"))
    if "--util-cap" not in extra:      # the cap is off by default (origin/main); the VENTUNO studies ran with 0.91
        extra = ("--util-cap", "0.91") + tuple(extra)
    p = subprocess.run([sys.executable, SCHED, "--networks-json", spec, "--solver", "heft", "--profiled", *extra],
                       cwd=tmp, capture_output=True, text=True, env=env)
    return p, spec, os.path.join(tmp, "schedules", f"scheduled_spec_{name}_heft_profiled.json")


@pytest.fixture()
def tmp(tmp_path):
    d = str(tmp_path)
    os.makedirs(os.path.join(d, "schedules"))
    os.makedirs(os.path.join(d, "plots"))
    return d


def test_within_cap_is_byte_identical(tmp):
    # NPU: nav 2 x 50 + sup 1 x 44 (+ the student, 10 x 1, if placed there) = 144-154 ms / 200 (within the cap)
    p_on, spec, out = _solve(tmp, "ok", _workload(200.0))
    assert p_on.returncode == 0, p_on.stdout[-2000:] + p_on.stderr[-2000:]
    assert "UTILCAP status=within_cap" in p_on.stdout
    on = open(out, "rb").read()
    side = json.load(open(uc.sidecar_path(out)))
    assert side["status"] == "within_cap" and side["util"]["HTP#0"] <= 0.91
    p_off, _, _ = _solve(tmp, "ok", _workload(200.0), "--util-cap", "off")
    assert p_off.returncode == 0 and "UTILCAP" not in p_off.stdout
    assert open(out, "rb").read() == on                                   # same schedule bytes, cap on or off
    assert "util_cap" not in json.load(open(out)).get("metadata", {})


def test_over_cap_degrades_along_the_ladder(tmp):
    # as written: NPU 100 + 2 x 44 (+ 10) = 188-198 / 200 > 0.91 (as the hard-smoke R0 15 Hz + S 5 Hz edge)
    ladder = [{"name": "sup 2.5 Hz but nav doubled", "networks": {"nav": {"period": 50.0}, "sup": {"period": 400.0, "num_instances": 0}}},
              {"name": "sup 5 Hz", "networks": {"sup": {"period": 200.0}}},
              {"name": "nav low rung", "networks": {"nav": {"as": "nav_lo"}}, "nodes": {"nav_lo": "navlo"}}]
    p, spec, out = _solve(tmp, "edge", _workload(100.0, ladder))
    assert p.returncode == 0, p.stdout[-3000:] + p.stderr[-2000:]
    assert "lower bound over the cap" in p.stdout                         # step 1: NPU-only 4 x 50 = 200 / 200 > cap, unsolved
    S = json.load(open(out))
    md = S["metadata"]["util_cap"]
    assert md["status"] == "degraded" and md["degradation"]["name"] == "sup 5 Hz"
    assert 0.72 - 1e-9 <= md["util"]["HTP#0"] <= 0.77 + 1e-9
    assert [t["step"] for t in md["tried"]] == ["as written", "sup 2.5 Hz but nav doubled", "sup 5 Hz"]
    assert json.load(open(md["degraded_spec"]))["networks"]["sup"]["num_instances"] == 1
    groups = os.path.join(tmp, "groups.json")
    json.dump({"stu": {"groups": [[0, 10]]}, "nav": {"groups": [[0, 5], [5, 9]]}, "sup": {"groups": [[0, 7]]}},
              open(groups, "w"))
    tab = os.path.join(tmp, "edge.table")
    subprocess.run([sys.executable, VQD, "table", out, spec, groups, "--out", tab, "--epochs", "4", "--warm", "1"],
                   check=True, capture_output=True)
    txt = open(tab).read()
    assert "util cap" in txt and "sup 5 Hz" in txt
    assert sum(1 for l in txt.splitlines() if l.startswith("e ") and l.split()[2] == "2") == 1   # one sup job
    tmeta = json.load(open(os.path.join(tmp, "edge.util_cap.json")))
    assert tmeta["status"] == "degraded" and tmeta["table_util"]["HTP#0"] == pytest.approx(md["util"]["HTP#0"])


def test_lower_rung_step_renames_node(tmp):
    ladder = [{"name": "nav low rung", "networks": {"nav": {"as": "nav_lo"}}, "nodes": {"nav_lo": "navlo"}}]
    p, spec, out = _solve(tmp, "rung", _workload(100.0, ladder))
    assert p.returncode == 0, p.stdout[-3000:] + p.stderr[-2000:]
    md = json.load(open(out))["metadata"]["util_cap"]
    assert md["degradation"]["name"] == "nav low rung" and md["nodes"] == {"nav_lo": "navlo"}
    groups = os.path.join(tmp, "groups.json")
    json.dump({"stu": {"groups": [[0, 10]]}, "navlo": {"groups": [[0, 3], [3, 6]]}, "sup": {"groups": [[0, 7]]}},
              open(groups, "w"))
    tab = os.path.join(tmp, "rung.table")
    subprocess.run([sys.executable, VQD, "table", out, spec, groups, "--out", tab, "--epochs", "4", "--warm", "1"],
                   check=True, capture_output=True)
    assert "node nav_lo navlo 100.000000 100.000000" in open(tab).read()


def test_no_fitting_step_is_infeasible(tmp):
    ladder = [{"name": "sup 5 Hz only", "networks": {"sup": {"period": 200.0}, "nav": {"period": 40.0}}}]
    p, spec, out = _solve(tmp, "bad", _workload(100.0, ladder))
    assert p.returncode == 3 and "UTILCAP status=infeasible" in p.stdout
    assert not os.path.exists(out)                                        # as written: NPU-only work 0.94 > cap, unsolved
    rec = json.load(open(uc.sidecar_path(spec)))
    assert rec["status"] == "infeasible" and [t["step"] for t in rec["tried"]] == ["as written", "sup 5 Hz only"]
    # solved but over the cap where the bound cannot see it (a network two kinds can run, over the cap on either):
    # the schedule is moved aside
    W = _workload(200.0)
    W["networks"] = {"big": {"id": 0, "period": 200.0, "window_duration": 200.0}}
    p, spec, out = _solve(tmp, "bad2", W)
    assert p.returncode == 3 and "step 'as written': util=" in p.stdout and "UTILCAP status=infeasible" in p.stdout
    assert not os.path.exists(out) and os.path.exists(os.path.splitext(out)[0] + ".overcap.json")
    assert json.load(open(uc.sidecar_path(out)))["status"] == "infeasible"


def test_lower_bound_from_gen_tree(tmp):
    _, spec, _ = _solve(tmp, "lb", _workload(100.0), "--util-cap", "off")
    S = json.load(open(spec))
    lb = uc.lower_bound_util(S)
    assert lb == {"htp": pytest.approx((2 * 50 + 2 * 44) / 200.0)}      # the student can also run on the A78C
    assert uc.lower_bound_over(S, {"htp": 0.91}) == [("htp", pytest.approx(0.94), 0.91)]


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))


# ---- Q580: the VENTUNO navigation ladder (default R2; support rate, then R2 -> R3, then rate, R5 last) ---------------
def test_vq_nav_ladder_default_r2():
    L = uc.vq_nav_ladder(None, 20, 10)
    assert L[0] == ("R2", 20, 10)
    assert L[:7] == [("R2", 20, 10), ("R2", 20, 5), ("R2", 20, 0), ("R3", 20, 10), ("R3", 20, 5), ("R3", 20, 0),
                     ("R2", 15, 10)]
    assert all(r != "R0" for r, _, _ in L)                      # R0 only as an explicit request
    i5 = [i for i, (r, _, _) in enumerate(L) if r == "R5"]
    assert i5 and min(i5) > max(i for i, (r, _, _) in enumerate(L) if r != "R5")   # R5 after every rate
    assert L[-1] == ("R5", 10, 0)


def test_vq_nav_ladder_explicit_r0_and_unchecked_rung():
    L = uc.vq_nav_ladder("R0", 15, 10)
    assert L[:6] == [("R0", 15, 10), ("R0", 15, 5), ("R0", 15, 0), ("R2", 15, 10), ("R2", 15, 5), ("R2", 15, 0)]
    assert L[6] == ("R3", 15, 10)
    N = uc.vq_nav_ladder("R2", 20, 0, checked=("R0", "R2", "R5"))   # R3 without a numerics check: left out
    assert N == [("R2", 20, 0), ("R2", 15, 0), ("R2", 10, 0), ("R5", 20, 0), ("R5", 15, 0), ("R5", 10, 0)]
    with pytest.raises(ValueError):
        uc.vq_nav_ladder("R4", 20, 0)
