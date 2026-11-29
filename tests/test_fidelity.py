"""Unit tests for xpu-rt/fidelity.py and fidelity_runtime.py (synthetic costs; no cost table needed)."""
import math, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "xpu-rt"))
import numpy as np
import fidelity as F
import fidelity_runtime as R


def _tasks():
    det = F.FidelityTask("det", 40, 40, [F.Level(f"w{w}", {"gemmini": c}, {"gemmini": [0.3, 0.3, 0.4]})
                                          for w, c in ((0.25, 9), (0.5, 14), (0.75, 20), (1.0, 26))])
    post = F.FidelityTask("post", 40, 40, [F.Level("p", {"rocket": 6})], deps=["det"], fixed_level=0)
    mpc = F.FidelityTask("mpc", 20, 20, [F.Level(f"it{n}", {"saturn": 0.5 + 0.5 * n}) for n in range(1, 9)], kind="anytime")
    return [det, post, mpc]


def _values(tasks):
    return F.ValueTable(tasks, {"modes": {"a": {"weight": {"det": 1.0, "mpc": 0.3}}, "b": {"weight": {"det": 0.3, "mpc": 1.0}}},
                                "values": {"mpc": {"*": [1 - math.exp(-n / 3) for n in range(1, 9)]},
                                           "det": {"*": [0.5, 0.75, 0.9, 1.0]}}})


def test_workload_structure():
    T = _tasks()
    wl, jobs, cu = F.build_workload(T, {"det": 2, "mpc": 3}, F.single_tile_platform())
    names = [op.operation_name for op in wl.operations]
    assert sum(n.startswith("det#0") for n in names) == 3            # 3 layer segments
    assert sum(n.startswith("mpc#0") for n in names) == 4            # mandatory + 3 increments
    i = names.index("mpc#0:O2")
    d = wl.operations[i].processing_times[cu.index("h0.saturn")]
    assert abs(d - 0.5) < 1e-9                                         # one ADMM increment
    assert wl.operations[i].processing_times[cu.index("h0.gemmini")] >= F.INF / 2


def test_greedy_matches_exact_and_modes_differ():
    T = _tasks(); V = _values(T); P = F.single_tile_platform()
    for m in ("a", "b"):
        g = F.allocate(T, V, m, P); e = F.allocate_exact(T, V, m, P)
        assert g.schedule.feasible
        assert g.value >= e.value - 1e-6 * max(1, e.value) or abs(g.value - e.value) / e.value < 0.02
    assert F.allocate(T, V, "a", P).levels != F.allocate(T, V, "b", P).levels


def test_truncate_beats_shed_under_overload():
    T = _tasks(); V = _values(T); P = F.single_tile_platform()
    F.PLAN_MARGIN = 1.1
    tab = {m: F.allocate(T, V, m, P) for m in ("a", "b")}
    mt = {m: (a.levels, R.table_from_schedule(a.schedule, T, P), 40.0) for m, a in tab.items()}
    seq = np.random.default_rng(0).choice(["a", "b"], size=1000)
    ov = R.Overload(burst_rate_hz=10, burst_ms=5)
    res = {p: R.simulate(T, mt, lambda t: seq[int(t // 40)], V, P, p, n_hyper=800, overload=ov).summary()
           for p in ("overrun", "shed", "truncate")}
    F.PLAN_MARGIN = 1.0
    assert res["truncate"]["value_frac"] >= res["shed"]["value_frac"] - 1e-9
    assert res["shed"]["value_frac"] > res["overrun"]["value_frac"]
    assert res["truncate"]["mpc"]["shed"] <= res["shed"]["mpc"]["shed"]


if __name__ == "__main__":
    for k, v in list(globals().items()):
        if k.startswith("test_"):
            v(); print("ok", k)
