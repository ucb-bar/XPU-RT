#!/usr/bin/env python3
"""seeded_search: a static-partition seed is a candidate, so the result is
never worse than the pinned partition (tracker C376).

    python3 xpu-rt/tests/test_seeded_search.py
"""

from __future__ import annotations

import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from workload import Operation, Workload  # noqa: E402
from seeded_search import partition_mask, restrict_workload, seeded_schedule  # noqa: E402

INF = float("inf")


def _wl():
    # two chains on two identical machines; each chain fits only if it keeps a machine to itself
    ops = []
    for j in range(2):
        prev = None
        for k in range(3):
            o = Operation([1.0, 1.0], predecessors=prev, operation_id=len(ops),
                          operation_name=f"j{j}o{k}", job_id=j, min_start_t=0.0, max_end_t=3.0)
            ops.append(o)
            prev = o
    return Workload(ops, ["M0", "M1"], np.array([[0.0, 0.5], [0.5, 0.0]]), job_names=["j0", "j1"])


def _bad_picker(wl):
    # puts everything on M0 back to back: misses
    n = len(wl.operations)
    alpha = np.zeros((n, 2)); alpha[:, 0] = 1.0
    return np.arange(n, dtype=float), alpha


def _asap_picker(wl):
    # each op on its first finite machine, as soon as its predecessor and machine are free
    n = len(wl.operations)
    pos = {id(o): i for i, o in enumerate(wl.operations)}
    t = np.zeros(n); alpha = np.zeros((n, 2)); free = [0.0, 0.0]; end = np.zeros(n)
    for i, o in enumerate(wl.operations):
        m = int(np.argmin([d if np.isfinite(d) else INF for d in o.processing_times]))
        s = max([free[m]] + [end[pos[id(p)]] for p in o.predecessors])
        t[i] = s; end[i] = s + o.processing_times[m]; free[m] = end[i]; alpha[i, m] = 1.0
    return t, alpha


def _score(wl):
    def f(t, alpha):
        c = alpha.argmax(axis=1)
        end = [t[i] + wl.operations[i].processing_times[c[i]] for i in range(len(t))]
        miss = sum(e > wl.operations[i].max_end_t + 1e-9 for i, e in enumerate(end))
        return (int(miss), float(max(end)))
    return f


class Seeded(unittest.TestCase):
    def test_restrict_keeps_only_allowed(self):
        wl = _wl()
        r = restrict_workload(wl, [[1]] * 6)
        for o in r.operations:
            self.assertEqual(o.processing_times[0], INF)
            self.assertEqual(o.processing_times[1], 1.0)
        self.assertIs(r.operations[1].predecessors[0], r.operations[0])

    def test_seed_beats_greedy(self):
        wl = _wl()
        pickers = {"bad": _bad_picker}
        t, a, info = seeded_schedule(wl, pickers, _score(wl))
        self.assertGreater(info["score"][0], 0)
        mask = partition_mask([o.job_id for o in wl.operations], {0: 0, 1: 1})
        pickers2 = {"bad": _bad_picker, "asap": _asap_picker}
        t, a, info = seeded_schedule(wl, pickers2, _score(wl), masks=[("p01", mask)])
        self.assertEqual(info["score"][0], 0)
        self.assertTrue(info["label"].startswith("p01/"))


if __name__ == "__main__":
    unittest.main()
