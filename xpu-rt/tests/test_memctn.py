"""memctn (shared-memory contention model) and its solver hooks."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from memctn import Demand, MemModel  # noqa: E402
from memctn_sched import Ledger, retime  # noqa: E402


def _model(kappa=1e12):
    return MemModel({"kappa": kappa, "rho": {"X": 0.5, "A": 2.0}, "rho_l2": {"X": 1.0, "A": 3.0},
                     "pi": {"a": {"X": 1.0, "A": 1.0}}, "mu": {"a": {"X4": 0.1, "X8": 0.1, "A4": 0.05, "A8": 0.05}},
                     "bytes": {"a": [100.0]}})


def test_coupling_and_slowdown():
    M = _model()
    x = M.demand("a", 0, "X", (0, 1, 2, 3), 10.0)        # 10 GB/s
    a = M.demand("a", 0, "A", (8, 9, 10, 11), 10.0)
    x2 = M.demand("a", 0, "X", (4, 5), 10.0)
    x3 = M.demand("a", 0, "X", (2, 3), 10.0)
    assert abs(x.p - 10.0) < 1e-12
    assert M.coupling(x, a) == 1.0 and M.coupling(x, x2) == 0.5 and M.coupling(x, x3) == 1.0
    assert abs(M.slowdown(x, [a]) - 2.0) < 1e-9               # 1 + 0.1 * 10
    assert M.slowdown(x, []) == 1.0


def test_ledger_stretch_integrates_partial_overlap():
    M = _model()
    L = Ledger(type("MC", (), {"model": M})())
    v = Demand(p=0.0, mu=0.1, kind="X", clusters=frozenset({0}))
    agg = Demand(p=10.0, mu=0.0, kind="A", clusters=frozenset({2}))
    L.commit(agg, 0.0, 5.0)
    # 10 ms of work: first 5 ms at s = 2 (2.5 ms of work), then 7.5 ms alone
    assert abs(L.stretch(v, 0.0, 10.0) - 12.5) < 1e-9
    assert abs(L.harm(Demand(p=10.0, mu=0.0, kind="A", clusters=frozenset({3})), 0.0, 5.0)) < 1e-12
    assert L.harm(Demand(p=10.0, mu=0.0, kind="X", clusters=frozenset({1})), 0.0, 5.0) == 0.0  # agg has mu 0


def test_retime_matches_hand_calculation():
    M = _model()
    v = Demand(p=0.0, mu=0.1, kind="X", clusters=frozenset({0}))
    agg = Demand(p=10.0, mu=0.0, kind="A", clusters=frozenset({2}))
    res = retime(M, [(0,), (8,)], np.array([10.0, 5.0]), [v, agg], [[], []], [0.0, 0.0], np.array([0.0, 0.0]),
                 ["v", "a"], [0, 0], np.array([np.inf, np.inf]))
    assert abs(res["end"][0, 0] - 12.5) < 1e-6 and abs(res["end"][0, 1] - 5.0) < 1e-6


def test_retime_gang_and_gate_order():
    M = _model()
    z = Demand(p=0.0, mu=0.0, kind="X", clusters=frozenset({0}))
    # op 1 (gang on 0,1) planned after op 0 on core 0; op 2 gated at 20 on core 1
    res = retime(M, [(0,), (0, 1), (1,)], np.array([3.0, 4.0, 1.0]), [z, z, z], [[], [], []], [0.0, 1.0, 20.0],
                 np.array([0.0, 1.0, 20.0]), ["p", "q", "r"], [0, 0, 0], np.array([np.inf] * 3))
    assert abs(res["start"][0, 1] - 3.0) < 1e-9 and abs(res["start"][0, 2] - 20.0) < 1e-9
