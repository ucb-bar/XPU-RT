#!/usr/bin/env python3
"""Tests of the board power model and power budget (xpu-rt/power_budget.py, 2026-12-02) and their scheduler / table
integration.

Unit part: budget resolution (off by default, spec and CLI), model resolution and spec overrides, the power of a schedule
(per-job energies x rates, active-power fallback from dispatch time, static terms of the kinds used, core groups), the
placement-free pre-screen, and the "hyperperiod_ms" ladder step.
Integration part (VENTUNO device model, solver heft): without a budget every output byte is as before (schedule and cap
sidecar); a budget above the plan's power keeps the schedule bytes and adds the power record; a budget below it degrades
along the fidelity ladder (a step whose job power alone is over the budget is skipped unsolved) and the table follows the
derived spec; a budget nothing fits exits 3.

    pytest xpu-rt/tests/test_power_budget.py
"""
from __future__ import annotations

import json
import os
import subprocess
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(HERE, ".."))

import power_budget as pb  # noqa: E402
import util_cap as uc  # noqa: E402

VQD = os.path.join(REPO, "runtime", "walker", "tools", "xw_vq_devices.py")
SCHED = os.path.join(REPO, "scripts", "run_xpurt_schedule.py")
VQ = {"hardware": {"profile": {"target": "qcs8275"}}}


# ----------------------------------------------------------------------------------------------------- unit
def test_resolve_budget():
    assert pb.resolve_budget(VQ) is None                                  # off by default, every target
    assert pb.resolve_budget(VQ, pb.parse_cli("4.5")) == 4.5
    assert pb.resolve_budget(VQ, pb.parse_cli("off")) is None
    s = {"hardware": {"profile": {"target": "qcs8275"}, "power_budget": 3.0}}
    assert pb.resolve_budget(s) == 3.0
    assert pb.resolve_budget(s, pb.parse_cli("off")) is None
    assert pb.resolve_budget(s, pb.parse_cli("6")) == 6.0                 # the CLI overrides the spec
    s["hardware"]["power_budget"] = {"above_idle_W": 2.5}
    assert pb.resolve_budget(s) == 2.5
    s["hardware"]["power_budget"] = False
    assert pb.resolve_budget(s) is None


def test_resolve_guard():
    assert pb.resolve_guard(VQ) == pb.DEFAULT_GUARD_W == 0.3
    assert pb.resolve_guard({"hardware": {"power_guard": 0.5}}) == 0.5
    assert pb.resolve_guard({"hardware": {"power_guard": 0.5}}, pb.parse_guard_cli("0")) == 0.0   # CLI wins
    assert pb.parse_guard_cli(None) is None


def test_resolve_model_overrides():
    m = pb.resolve_model(VQ)
    assert m["energy_mJ"]["stu"] == pb.DEFAULT_MODELS["qcs8275"]["energy_mJ"]["stu"]
    s = {"hardware": {"profile": {"target": "qcs8275"}, "power_model": {"energy_mJ": {"stu": 9.0}, "static_W": {"gpu": 0.5}}}}
    m = pb.resolve_model(s)
    assert m["energy_mJ"]["stu"] == 9.0 and m["energy_mJ"]["da2"] == pb.DEFAULT_MODELS["qcs8275"]["energy_mJ"]["da2"]
    assert m["static_W"]["gpu"] == 0.5
    assert pb.resolve_model({"hardware": {"profile": {"target": "spacemit_x60"}}}) == \
        {"energy_mJ": {}, "active_W": {}, "static_W": {}}                 # no defaults for other targets


def test_schedule_power_terms():
    S = {"hyperperiod_ms": 100.0,
         "networks": {"stu": {"period": 20.0, "num_instances": 5}, "da2": {"num_instances": 1},
                      "da2s": {"num_instances": 1}, "mpc": {"period": 20.0, "num_instances": 5}}}
    model = {"energy_mJ": {"stu": 5.0, "da2": 150.0}, "active_W": {"htp": 8.0, "gpu": 2.0, "cpu_p": 1.0},
             "static_W": {"htp": 0.5, "gpu": 0.2, "cpu_e": 0.3}}
    D = [{"job_name": f"stu{i}", "hardware_target": "HTP#0", "duration": 1.0} for i in range(5)]
    D += [{"job_name": "da2", "hardware_target": "HTP#0", "duration": 20.0},
          {"job_name": "da2s", "hardware_target": "HTP#0", "duration": 10.0}]           # no energy: 8 W x 10 ms
    D += [{"job_name": f"mpc{i}", "hardware_target": "GPU#0+CPU_P#0+CPU_P#1", "duration": 10.0} for i in range(5)]
    p = pb.schedule_power(S, D, model)
    assert p["jobs_W"]["stu"] == pytest.approx(0.25) and p["jobs_W"]["da2"] == pytest.approx(1.5)
    assert p["jobs_W"]["da2s"] == pytest.approx(0.8)                      # the "da2" energy is not taken for "da2s"
    assert p["jobs_W"]["mpc"] == pytest.approx(5 * 10 * (2.0 + 1.0 + 1.0) / 100.0)   # a core group: every machine's kind
    assert p["static_W"] == {"gpu": 0.2, "htp": 0.5}                      # only kinds the plan uses (no cpu_e)
    assert p["P_W"] == pytest.approx(0.25 + 1.5 + 0.8 + 2.0 + 0.7)
    assert sorted(p["fallback"]) == ["da2s", "mpc"]
    assert pb.spec_power(S, model) is None                                # a network without an energy: no pre-screen
    S2 = {"hyperperiod_ms": 100.0, "networks": {"stu": {"num_instances": 5}, "da2": {"identifier": "da2"}}}
    assert pb.spec_power(S2, model) == pytest.approx(0.25 + 1.5)
    assert pb.over_budget(1.75, 1.75) is False and pb.over_budget(1.7501, 1.75) is True


def test_schedule_power_profiled():
    """power-pareto: profiled per-placement energies (hardware.power_profile) replace the fitted ones where given; the
    device set's static is the largest profiled in-use static on it; other kinds keep the fitted static; power_source
    "fitted" ignores the profile; the pre-screen takes the cheapest placement"""
    model = {"energy_mJ": {"stu": 5.0, "mpc": 37.0}, "active_W": {"htp": 8.0, "gpu": 2.0, "cpu_p": 1.0},
             "static_W": {"htp": 0.5, "gpu": 0.2, "cpu_e": 0.3}}
    prof = {"stu": {"htp": {"1": {"energy_mJ": 4.0, "static_W": 0.3}}},
            "mpc": {"cpu_p+gpu": {"5": {"energy_mJ": 40.0, "static_W": 0.25}}, "gpu": {"1": {"energy_mJ": 20.0, "static_W": -0.01}}}}
    S = {"hyperperiod_ms": 100.0, "hardware": {"power_profile": prof},
         "networks": {"stu": {"num_instances": 5}, "mpc": {"num_instances": 5}, "map": {"num_instances": 1}}}
    D = [{"job_name": f"stu{i}", "hardware_target": "HTP#0", "duration": 1.0} for i in range(5)]
    D += [{"job_name": f"mpc{i}", "hardware_target": "GPU#0+CPU_P#0+CPU_P#1+CPU_P#2+CPU_P#3", "duration": 10.0} for i in range(3)]
    D += [{"job_name": f"mpc{i}", "hardware_target": "GPU#0", "duration": 17.0} for i in range(3, 5)]
    D += [{"job_name": "map", "hardware_target": "CPU_E#0", "duration": 2.0}]
    p = pb.schedule_power(S, D, model)
    assert p["source"] == "profiled"
    assert p["jobs_W"]["stu"] == pytest.approx(5 * 4.0 / 100)
    assert p["jobs_W"]["mpc"] == pytest.approx((3 * 40.0 + 2 * 20.0) / 100)          # per instance, its placement
    assert p["jobs_W"]["map"] == pytest.approx(0.0)                                    # no energy, no active_W for cpu_e
    assert p["static_W"] == {"htp": 0.3, "cpu_p+gpu": 0.25, "cpu_e": 0.3}             # gpu covered (its static clipped to 0)
    assert p["P_W"] == pytest.approx(0.2 + 1.6 + 0.3 + 0.25 + 0.3)
    assert pb.placement_key("GPU#0+CPU_P#0+CPU_P#1+CPU_P#2+CPU_P#3") == ("cpu_p+gpu", 5)
    assert pb.spec_power(dict(S, networks={"stu": {"num_instances": 5}, "mpc": {"num_instances": 5}}), model) == pytest.approx(0.2 + 1.0)
    F = dict(S, hardware={"power_profile": prof, "power_source": "fitted"})
    q = pb.schedule_power(F, D, model)
    assert "source" not in q and q["jobs_W"]["mpc"] == pytest.approx(5 * 37.0 / 100)
    S0 = {k: v for k, v in S.items() if k != "hardware"}
    assert pb.schedule_power(S0, D, model) == q                                        # no profile: the fitted path


def test_profiled_static_ramps_with_duty():
    """the in-use static S reaches its value at device duty static_duty0 and ramps linearly below it"""
    model = {"energy_mJ": {}, "active_W": {}, "static_W": {"htp": 0.5}}
    prof = {"stu": {"htp": {"1": {"energy_mJ": 4.0, "static_W": 0.8, "static_duty0": 0.2}}}}
    S = {"hyperperiod_ms": 100.0, "hardware": {"power_profile": prof}, "networks": {"stu": {"num_instances": 5}}}
    D = [{"job_name": f"stu{i}", "hardware_target": "HTP#0", "duration": 2.0} for i in range(5)]    # duty 0.1
    p = pb.schedule_power(S, D, model)
    assert p["static_W"] == {"htp": pytest.approx(0.4)} and p["P_W"] == pytest.approx(0.2 + 0.4)
    D = [{"job_name": f"stu{i}", "hardware_target": "HTP#0", "duration": 6.0} for i in range(5)]    # duty 0.3: saturated
    assert pb.schedule_power(S, D, model)["static_W"] == {"htp": pytest.approx(0.8)}


def test_hyperperiod_step():
    S = {"hyperperiod_ms": 100.0,
         "networks": {"stu": {"id": 0, "period": 20.0, "window_duration": 20.0, "num_instances": 5},
                      "da2": {"id": 1, "num_instances": 1}, "sup": {"id": 2, "num_instances": 1}},
         "edges": []}
    A = uc.apply_step(S, {"name": "nav 5 Hz", "hyperperiod_ms": 200.0})
    assert A["hyperperiod_ms"] == 200.0 and A["networks"]["stu"]["num_instances"] == 10
    assert A["networks"]["da2"]["num_instances"] == 1                     # once per (longer) plan period
    B = uc.apply_step(S, {"name": "sup 5 Hz", "hyperperiod_ms": 200.0,
                          "networks": {"da2": {"period": 100.0}, "sup": {"period": 200.0}}})
    assert B["networks"]["da2"] == {"id": 1, "num_instances": 2, "period": 100.0, "window_duration": 100.0}
    assert B["networks"]["sup"]["num_instances"] == 1 and S["hyperperiod_ms"] == 100.0


# ----------------------------------------------------------------------------------------------------- integration
PROFILE = {
    "stu": {"H": {"1": [1.0]}},
    "nav": {"H": {"1": [20.0, 30.0]}},
    "nav_lo": {"H": {"1": [10.0, 10.0]}},
    "sup": {"H": {"1": [44.0]}},
    "_src": {"test": "synthetic"},
}
MODEL = {"energy_mJ": {"stu": 5.0, "nav": 400.0, "nav_lo": 150.0, "sup": 300.0},
         "active_W": {"htp": 8.0}, "static_W": {"htp": 0.5}}
# as written: stu 50 Hz 0.25 W + nav 10 Hz 4.0 W + sup 5 Hz 1.5 W + static 0.5 W = 6.25 W (NPU 154 / 200 ms: within the cap)


def _workload(ladder=None, budget=None):
    W = {"hyperperiod_ms": 200.0,
         "scheduler": {"random_seed": 42, "use_profiled": True, "prune_periodic": False,
                       "restrict_makespan_to_nonperiodic": False, "machine_combination_mode": "shard",
                       "enable_impls": False, "enforce_same_processor_combinations": True},
         "networks": {"stu": {"id": 0, "period": 20.0, "window_duration": 20.0},
                      "nav": {"id": 1, "period": 100.0, "window_duration": 100.0},
                      "sup": {"id": 2, "period": 200.0, "window_duration": 200.0}},
         "edges": []}
    if ladder is not None:
        W["scheduler"]["fidelity_ladder"] = ladder
    return W


def _solve(tmp, name, W, *extra, model=MODEL, budget=None, guard=None):
    gen = os.path.join(tmp, "gen")
    if not os.path.isdir(gen):
        json.dump(PROFILE, open(os.path.join(tmp, "prof.json"), "w"))
        subprocess.run([sys.executable, VQD, "gen", os.path.join(tmp, "prof.json"), "--out", gen], check=True,
                       capture_output=True)
    wl = os.path.join(tmp, f"wl_{name}.json")
    json.dump(W, open(wl, "w"))
    spec = os.path.join(tmp, f"spec_{name}.json")
    subprocess.run([sys.executable, VQD, "spec", wl, "--gen", gen, "--out", spec], check=True, capture_output=True)
    if model is not None or budget is not None or guard is not None:     # the spec tool writes "hardware": add after it
        S = json.load(open(spec))
        if model is not None:
            S["hardware"]["power_model"] = model
        if budget is not None:
            S["hardware"]["power_budget"] = budget
        if guard is not None:
            S["hardware"]["power_guard"] = guard
        json.dump(S, open(spec, "w"))
    env = dict(os.environ, MPLBACKEND="Agg", XPURT_UNSUPPORTED_PENALTY_MS="100000")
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


LADDER = [{"name": "sup 2.5 Hz", "hyperperiod_ms": 400.0, "networks": {"sup": {"period": 400.0}}},   # 0.25 + 4 + 0.75 + 0.5 = 5.5
          {"name": "sup off", "networks": {"sup": None}},                                            # 4.75
          {"name": "nav low rung", "networks": {"nav": {"as": "nav_lo"}}, "nodes": {"nav_lo": "navlo"}}]   # 3.75


def test_no_budget_is_byte_identical(tmp):
    p0, spec, out = _solve(tmp, "nb", _workload(LADDER))
    assert p0.returncode == 0 and "POWERBUDGET" not in p0.stdout
    s0, c0 = open(out, "rb").read(), open(uc.sidecar_path(out), "rb").read()
    p1, _, _ = _solve(tmp, "nb", _workload(LADDER), "--power-budget", "off")
    assert p1.returncode == 0 and open(out, "rb").read() == s0 and open(uc.sidecar_path(out), "rb").read() == c0
    assert "power_budget" not in json.load(open(uc.sidecar_path(out)))
    # a budget the plan meets: the same schedule bytes; the sidecar gains the power record
    p2, _, _ = _solve(tmp, "nb", _workload(LADDER), "--power-budget", "8")    # default guard 0.3: limit 7.7
    assert p2.returncode == 0 and "POWERBUDGET step 'as written': P=6.25" in p2.stdout
    assert open(out, "rb").read() == s0
    rec = json.load(open(uc.sidecar_path(out)))["power_budget"]
    assert rec["status"] == "within_budget" and rec["power"]["P_W"] == pytest.approx(6.25)
    assert rec["budget_above_idle_W"] == 8.0 and rec["guard_W"] == 0.3 and rec["limit_W"] == pytest.approx(7.7)


def test_over_budget_degrades_and_tables(tmp):
    p, spec, out = _solve(tmp, "deg", _workload(LADDER), "--power-budget", "4.0", "--power-guard", "0")
    assert p.returncode == 0, p.stdout[-3000:] + p.stderr[-2000:]
    assert "job power 5.75 W over the limit 4.0 W: not solved" in p.stdout      # placement-free pre-screen
    md = json.load(open(out))["metadata"]["util_cap"]
    assert md["status"] == "degraded" and md["degradation"]["name"] == "nav low rung"
    assert md["power_budget"]["power"]["P_W"] == pytest.approx(3.75)
    assert [t["step"] for t in md["power_budget"]["tried"]] == ["as written", "sup 2.5 Hz", "sup off", "nav low rung"]
    groups = os.path.join(tmp, "groups.json")
    json.dump({"stu": {"groups": [[0, 10]]}, "navlo": {"groups": [[0, 3], [3, 6]]}, "sup": {"groups": [[0, 7]]}},
              open(groups, "w"))
    tab = os.path.join(tmp, "deg.table")
    subprocess.run([sys.executable, VQD, "table", out, spec, groups, "--out", tab, "--epochs", "4", "--warm", "1"],
                   check=True, capture_output=True)
    txt = open(tab).read()
    assert "node nav_lo navlo 100.000000 100.000000" in txt and "nav low rung" in txt
    tm = json.load(open(os.path.join(tmp, "deg.util_cap.json")))
    assert tm["power_budget"]["power"]["P_W"] == pytest.approx(3.75)
    # the spec's own budget works the same: as written is solved (6.25 W > 6), the first step (5.5 W) fits
    p, _, out = _solve(tmp, "deg6", _workload(LADDER), "--power-guard", "0", budget=6.0)
    md = json.load(open(out))["metadata"]["util_cap"]
    assert md["degradation"]["name"] == "sup 2.5 Hz" and md["power_budget"]["power"]["P_W"] == pytest.approx(5.5)
    assert [t["step"] for t in md["power_budget"]["tried"]] == ["as written", "sup 2.5 Hz"]
    assert md["power_budget"]["tried"][0]["over_budget"] is True


def test_guard_band(tmp):
    # as written 6.25 W: within a 6.5 W budget planned to the budget itself, over it with the default 0.3 W guard (6.2)
    p0, _, out = _solve(tmp, "g0", _workload(LADDER), "--power-budget", "6.5", "--power-guard", "0")
    assert p0.returncode == 0 and json.load(open(uc.sidecar_path(out)))["power_budget"]["status"] == "within_budget"
    p1, _, out = _solve(tmp, "g1", _workload(LADDER), "--power-budget", "6.5")
    assert p1.returncode == 0 and "guard_W=0.3 limit_W=6.2" in p1.stdout
    md = json.load(open(out))["metadata"]["util_cap"]
    assert md["degradation"]["name"] == "sup 2.5 Hz" and md["power_budget"]["guard_W"] == 0.3
    assert md["power_budget"]["limit_W"] == pytest.approx(6.2)
    # the spec's guard: 1.2 -> limit 5.3, the 4.75 W step
    p2, _, out = _solve(tmp, "g2", _workload(LADDER), "--power-budget", "6.5", guard=1.2)
    md = json.load(open(out))["metadata"]["util_cap"]
    assert p2.returncode == 0 and md["degradation"]["name"] == "sup off" and md["power_budget"]["guard_W"] == 1.2


def test_budget_without_cap_and_infeasible(tmp):
    # cap off, budget on: the budget alone drives the ladder
    p, spec, out = _solve(tmp, "nc", _workload(LADDER), "--util-cap", "off", "--power-budget", "4.0", "--power-guard", "0")
    assert p.returncode == 0 and "UTILCAP caps" not in p.stdout
    assert json.load(open(out))["metadata"]["util_cap"]["degradation"]["name"] == "nav low rung"
    # nothing fits 2 W: exit 3, records beside the spec
    p, spec, out = _solve(tmp, "inf", _workload(LADDER), "--power-budget", "2.0")
    assert p.returncode == 3 and "fits the cap and the power budget" in p.stdout
    rec = json.load(open(uc.sidecar_path(spec)))
    assert rec["status"] == "infeasible" and rec["power_budget"]["status"] == "infeasible"


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))


def test_energy_profile_into_spec(tmp):
    """power-pareto: a PROFILE "_energy" block reaches the spec as hardware.power_profile (device-set keys); without it
    the device model and the spec are byte-identical to before"""
    outs = {}
    for tag, P in (("plain", PROFILE), ("energy", dict(PROFILE, _energy={"stu": {"H": {"1": {"energy_mJ": 4.4, "static_W": 0.7}}},
                                                                      "nav": {"S": {"5": {"energy_mJ": 1.0, "static_W": 0.0}}}}))):
        d = os.path.join(tmp, tag)
        os.makedirs(d)
        json.dump(P, open(os.path.join(d, "prof.json"), "w"))
        subprocess.run([sys.executable, VQD, "gen", os.path.join(d, "prof.json"), "--out", os.path.join(d, "gen")], check=True,
                       capture_output=True)
        json.dump(_workload(), open(os.path.join(d, "wl.json"), "w"))
        subprocess.run([sys.executable, VQD, "spec", os.path.join(d, "wl.json"), "--gen", os.path.join(d, "gen"), "--out",
                        os.path.join(d, "spec.json")], check=True, capture_output=True)
        outs[tag] = (json.load(open(os.path.join(d, "gen", "device_model.json"))), json.load(open(os.path.join(d, "spec.json"))))
    dm, sp = outs["plain"]
    assert "energy" not in dm and "power_profile" not in sp["hardware"]
    dm, sp = outs["energy"]
    assert sp["hardware"]["power_profile"] == {"stu": {"htp": {"1": {"energy_mJ": 4.4, "static_W": 0.7}}},
                                               "nav": {"cpu_p+gpu": {"5": {"energy_mJ": 1.0, "static_W": 0.0}}}}
    a, b = dict(outs["plain"][1]), dict(outs["energy"][1])
    a["hardware"] = {k: v for k, v in a["hardware"].items() if k != "gen_root"}
    b["hardware"] = {k: v for k, v in b["hardware"].items() if k not in ("power_profile",)}
    for x in (a, b):
        x["hardware"].pop("profile", None)
        for n in x["networks"].values():
            n.pop("dispatch_deps_path", None)
    assert a == b                                                         # nothing else in the spec changes


# ----------------------------------------------------------------------------------------------------- re-place first
LADDER_SF = LADDER[:2] + [dict(LADDER[2], name="nav same-quality form", same_fidelity=True)]


def test_replace_first_walk_order(tmp):
    """Dima 2026-12-03: with a budget, same-fidelity steps are tried before fidelity-lowering ones (default on with the
    fitted model); --power-replace off keeps the ladder order"""
    p, _, out = _solve(tmp, "rf", _workload(LADDER_SF), "--power-budget", "5.0", "--power-guard", "0")
    assert p.returncode == 0 and "POWERBUDGET replace_first=True" in p.stdout
    md = json.load(open(out))["metadata"]["util_cap"]
    assert md["degradation"]["name"] == "nav same-quality form" and md["power_budget"]["replace_first"] is True
    assert [t["step"] for t in md["power_budget"]["tried"]] == ["as written", "nav same-quality form"]
    p, _, out = _solve(tmp, "rf0", _workload(LADDER_SF), "--power-budget", "5.0", "--power-guard", "0", "--power-replace", "off")
    md = json.load(open(out))["metadata"]["util_cap"]
    assert md["degradation"]["name"] == "sup off" and md["power_budget"]["replace_first"] is False
    assert pb.walk_order([{"name": "a"}, {"name": "b", "same_fidelity": True}], True) == [{"name": "b", "same_fidelity": True}, {"name": "a"}]
    assert pb.resolve_replace(VQ) is True                                                  # fitted model: on
    assert pb.resolve_replace({"hardware": {"power_profile": {"x": {}}}}) is pb.PROFILED_REPLACE_DEFAULT
    assert pb.resolve_replace({"hardware": {"power_profile": {"x": {}}, "power_source": "fitted"}}) is True
    assert pb.resolve_replace(VQ, pb.parse_replace_cli("off")) is False


def test_no_budget_ignores_replace(tmp):
    p0, _, out = _solve(tmp, "nr", _workload(LADDER_SF))
    s0 = open(out, "rb").read()
    p1, _, _ = _solve(tmp, "nr", _workload(LADDER_SF), "--power-replace", "on")
    assert p1.returncode == 0 and open(out, "rb").read() == s0 and "POWERBUDGET" not in p1.stdout


CPSAT_PY = os.environ.get("XPURT_CPSAT_PYTHON", "/scratch2/dima/k3_rt/venv/bin/python")


@pytest.mark.skipif(not os.path.exists(CPSAT_PY), reason="no ortools interpreter")
def test_profiled_replacement_cpsat(tmp):
    """profiled model + re-placement on: an over-budget plan (the MPC on the faster, hungrier A78C x4) is re-solved under
    the profiled mean-power cap and CP-SAT moves the MPC to the GPU at the same fidelity; off: it degrades / fails"""
    P = {"stu": {"H": {"1": [1.0]}}, "mpc": {"G": {"1": [15.0]}, "B": {"4": [8.0]}}, "_src": {"test": "synthetic"},
         "_energy": {"stu": {"H": {"1": {"energy_mJ": 5.0, "static_W": 0.0}}},
                     "mpc": {"B": {"4": {"energy_mJ": 60.0, "static_W": 0.0}}, "G": {"1": {"energy_mJ": 20.0, "static_W": 0.0}}}}}
    json.dump(P, open(os.path.join(tmp, "prof2.json"), "w"))
    gen = os.path.join(tmp, "gen2")
    subprocess.run([sys.executable, VQD, "gen", os.path.join(tmp, "prof2.json"), "--out", gen], check=True, capture_output=True)
    W = {"hyperperiod_ms": 100.0,
         "scheduler": {"random_seed": 42, "use_profiled": True, "prune_periodic": False, "restrict_makespan_to_nonperiodic": False,
                       "machine_combination_mode": "shard", "enable_impls": False, "enforce_same_processor_combinations": True},
         "networks": {"stu": {"id": 0, "period": 20.0, "window_duration": 20.0}, "mpc": {"id": 1, "period": 20.0, "window_duration": 20.0}},
         "edges": []}
    env = dict(os.environ, MPLBACKEND="Agg", XPURT_UNSUPPORTED_PENALTY_MS="100000", XPURT_CPSAT_PYTHON=CPSAT_PY, XPURT_CPSAT_WORKERS="1")
    env.setdefault("XPURT_CODEGEN_CONTRACT", os.path.join(REPO, "data", "k3_mmkopt", "contract_k3ir_mm.json"))
    outs = {}
    for tag, rep in (("rp1", "on"), ("rp0", "off")):
        wl, spec = os.path.join(tmp, f"wl_{tag}.json"), os.path.join(tmp, f"spec_{tag}.json")
        json.dump(W, open(wl, "w"))
        subprocess.run([sys.executable, VQD, "spec", wl, "--gen", gen, "--out", spec], check=True, capture_output=True)
        S = json.load(open(spec))
        assert set(S["hardware"]["power_profile"]["mpc"]) == {"cpu_p", "gpu"}
        p = subprocess.run([sys.executable, SCHED, "--networks-json", spec, "--solver", "cpsat", "--cpsat-time-limit", "20",
                            "--profiled", "--util-cap", "off", "--power-budget", "1.3", "--power-guard", "0", "--power-replace", rep],
                           cwd=tmp, capture_output=True, text=True, env=env)
        outs[tag] = (p, os.path.join(tmp, "schedules", f"scheduled_spec_{tag}_cpsat_profiled.json"))
    p, out = outs["rp1"]
    assert p.returncode == 0, p.stdout[-3000:] + p.stderr[-2000:]
    assert "re-placed: P=1.25" in p.stdout
    rec = json.load(open(uc.sidecar_path(out)))["power_budget"]
    assert rec["status"] == "re-placed" and rec["power"]["P_W"] == pytest.approx(1.25)
    D = json.load(open(out))["dispatches"]
    assert all(v["hardware_target"] == "GPU#0" for v in D.values() if v["job_name"].startswith("mpc"))
    p, out = outs["rp0"]
    assert p.returncode == 3 and "re-placed" not in p.stdout                       # no ladder: infeasible without re-placement
