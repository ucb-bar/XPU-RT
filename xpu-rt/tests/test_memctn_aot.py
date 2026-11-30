"""Ahead-of-time memctn inputs: traffic prediction (memctn_traffic) and the MemModel fields it fills."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import memctn as MC  # noqa: E402
import memctn_traffic as T  # noqa: E402

KIB, MIB = 1024, 1024 * 1024
HW = {"bw_gbps": {"X": {"dram_read": 8.0, "dram_write": 8.0, "l2_read": 16.0}},
      "mu_unit": {"X": 0.02}, "mu_unit_l2": {"X": 0.01}}


def test_conv_traffic_rereads():
    conv = "N=1;IC=64;IH=40;IW=40;OC=128;OH=40;OW=40;KH=3;KW=3"
    I, Wt, O = 64 * 40 * 40, 128 * 64 * 9 + 4 * 128, 128 * 40 * 40
    big_l2 = T.predict_traffic("conv2d_s8", conv, l1=64 * KIB, l2_eff=2 * MIB, oc_tile=16, rfo=1.0)
    assert big_l2.R == Wt + I + O and big_l2.W == O
    assert big_l2.Q == Wt + I * 8 + 2 * O                   # input > L1/2: re-streamed per 16-channel block
    small_l2 = T.predict_traffic("conv2d_s8", conv, l1=64 * KIB, l2_eff=64 * KIB, oc_tile=16, rfo=1.0)
    assert small_l2.R == Wt + I * 8 + O                      # ... and from DRAM when it overflows the L2 share


def test_elementwise_and_unknown():
    t = T.predict_traffic("silu_s8", "n=1000", l1=64 * KIB, l2_eff=MIB, rfo=0.0)
    assert (t.R, t.W, t.Q) == (1000, 1000, 2000)
    assert not T.predict_traffic("mystery", "x=1", 1, 1).known


def test_group_demand_fractions():
    tr = T.Traffic(R=8e6, W=0.0, Q=16e6, known=True)         # 1 ms of DRAM, 1 ms of L2 at the solo bandwidths
    gd = T.group_demand(tr, 4.0, HW, "X")
    assert abs(gd.f_dram - 0.25) < 1e-9 and abs(gd.f_l2 - 0.25) < 1e-9
    assert abs(gd.mu - (0.02 * 0.25 + 0.01 * 0.25)) < 1e-12
    capped = T.group_demand(T.Traffic(16e6, 0, 64e6, True), 1.0, HW, "X")
    assert capped.f_dram == 1.0 and capped.f_l2 == 0.0


def _params(**extra):
    p = {"kappa": 50.0, "rho": {"X": 0.5, "A": 0.5}, "pi": {"n": {"X": 1.0}}, "mu": {"n": {"X4": 0.1}},
         "bytes": {"n": [1.0, 2.0]}}
    p.update(extra)
    return p


def test_memmodel_aot_fields_and_fallback():
    old = MC.MemModel(_params())
    d0 = old.demand("n", 1, "X", (5,), 2.0)
    assert d0.p == 1.0 and d0.mu == 0.1 and d0.clusters == frozenset({1})
    new = MC.MemModel(_params(bytes_k={"n": {"X": [3.0, 4.0]}}, bytes_w_k={"n": {"X": [0.0, 2.0]}},
                              pi_w={"X": 0.5, "A": 0.5}, mu_g={"n": {"X": [0.3, 0.4]}},
                              l2_mb_k={"n": {"X": [0.0, 6.0]}}, cpu_cluster={"5": 7}))
    d1 = new.demand("n", 1, "X", (5,), 2.0)
    assert d1.p == (4.0 + 0.5 * 2.0) / 2.0 and d1.mu == 0.4 and d1.q == 3.0 and d1.clusters == frozenset({7})
    assert new.demand("other", 0, "X", (0,), 1.0).p == 0.0   # unknown model: no pressure


def test_ledger_overlapping_matches_brute_force():
    import random
    from memctn_sched import Ledger

    class _MC:
        model = None
    led = Ledger(_MC())
    rng = random.Random(1)
    items = []
    for _ in range(400):
        s = rng.uniform(0, 100); e = s + rng.choice([0.01, 0.5, 3.0, 20.0]) * rng.random()
        led.commit(object(), s, e); items.append((s, e))
    for _ in range(300):
        a = rng.uniform(-5, 105); b = a + rng.uniform(0, 10)
        got = sorted((it[0], it[1]) for it in led._overlapping(a, b))
        want = sorted((s, e) for s, e in items if s < b and e > a + 1e-9)
        assert got == want


def test_producer_aware_demand_moves_input_reads_to_l2():
    p = _params(bytes_k={"n": {"X": [2.0]}}, l2_mb_k={"n": {"X": [1.0]}}, mu_g={"n": {"X": [0.03]}},
                in_mb_k={"n": {"X": [1.0]}}, f_k={"n": {"X": [[0.5, 0.1]]}},
                mu_unit={"X": 0.05}, mu_unit_l2={"X": 0.01},
                bw_gbps={"X": {"dram_read": 10.0, "l2_read": 20.0}})
    m = MC.MemModel(p)
    assert m.producer_aware
    d0 = m.demand("n", 0, "X", (0,), 1.0)
    d1 = m.demand("n", 0, "X", (0,), 1.0, local=1.0)
    assert (d0.p, d0.q, d0.mu) == (2.0, 1.0, 0.03)
    assert abs(d1.p - 1.0) < 1e-12 and abs(d1.q - 2.0) < 1e-12        # 1 MB moved from DRAM to L2
    assert abs(d1.mu - (0.05 * (0.5 - 0.1) + 0.01 * (0.1 + 0.05))) < 1e-12
    assert MC.MemModel(_params()).demand("n", 0, "X", (0,), 1.0, local=1.0).p == 1.0   # old files: unchanged


def test_local_fraction_needs_same_cluster_and_no_eviction():
    from memctn_sched import Ledger, MemContext
    import numpy as np

    class Op:
        def __init__(self, preds=()):
            self.predecessors, self.job_id, self.operation_id = list(preds), 0, 0
    a = Op(); b = Op([a])
    p = _params(cpu_cluster={"0": 0, "1": 0, "2": 1}, l2_mb_cluster={"0": 4.0, "1": 4.0},
                in_mb_k={"n": {"X": [1.0]}}, f_k={"n": {"X": [[0.5, 0.1]]}}, mu_unit={"X": 0.05},
                bw_gbps={"X": {"dram_read": 10.0, "l2_read": 20.0}}, machines={"CPU_P": [0, "X"]})
    m = MC.MemModel(p)
    combos = [["CPU_P#0"], ["CPU_P#1"], ["CPU_P#2"]]
    mc = MemContext(m, [a, b], combos, np.ones((2, 3)), [""])
    placed = lambda q: (0, 1.0)                                  # producer on cpu 0 (cluster 0), ended at 1
    assert mc.local_fraction(1, 1, 1.5, placed) == 1.0          # cpu 1 shares cluster 0
    assert mc.local_fraction(1, 2, 1.5, placed) == 0.0          # cpu 2 is another cluster
    led = Ledger(mc)
    led.commit(MC.Demand(p=10.0, mu=0.0, kind="X", clusters=frozenset({0}), q=0.0), 1.0, 1.5)   # 5 MB streamed
    assert mc.local_fraction(1, 1, 1.5, placed, led) == 0.0     # > 0.5 x 4 MB: evicted
