"""Solver-side use of the shared-memory contention model (memctn.MemModel).

Three pieces, all behind one adapter (`MemContext`) built once per workload:

* `MemContext`   per (op, machine combination): the dispatch's `Demand` (pressure, sensitivity, kind, L2 clusters),
                 computed from the op's isolated duration on that combination. This is the only place where the
                 workload is mapped to the model (job name -> model, dispatch id -> group, machines -> cpus).
* `Ledger`       the list-scheduling view (schedule_decoder): for a candidate placement, `stretch` integrates the
                 op's progress through the load of the already committed dispatches (time-varying effective cost),
                 `harm` is the extra time the candidate would add to the committed dispatches it overlaps, `commit`
                 records it. Cost per query: O(number of committed dispatches overlapping the candidate).
* `retime`       a fluid re-timing of a whole table under the walker's semantics (per-core order by planned start,
                 gangs, time-triggered roots, work-conserving chains, the previous instance of a network before the
                 next, optional drop-doomed shedding): every running dispatch progresses at 1 / s(t) with s from the
                 set running at t. It scores candidate schedules and gives the table its contention-aware durations.

The model's parameters come from a JSON file (XPURT_MEMCTN or workload.memctn_params); see memctn.py.
"""
from __future__ import annotations

import bisect
import os
import re

import numpy as np

from memctn import MemModel

_EPS = 1e-9


K3_MACHINES = {"CPU_P": (0, "X"), "CPU_E": (8, "A")}


def machine_cpu(m: str, machines: dict | None = None) -> int:
    """'CPU_P#3' -> 3 (X100 harts 0-7), 'CPU_E#2' -> 10 (A100 harts 8-15). A parameter file may map other machine
    types to hart bases ("machines": {"CPU_P": [0, "B"], "CPU_E": [4, "L"], "HTP": [16, "H"], "GPU": [18, "G"]} on the
    VENTUNO Q), with the kind letter used for the model's per-kind parameters."""
    t, i = m.split("#")
    return int((machines or K3_MACHINES)[t][0]) + int(i)


def machine_kind(m: str, machines: dict | None = None) -> str:
    return (machines or K3_MACHINES)[m.split("#")[0]][1]


def node_of_job(job: str, known=None) -> str:
    """Network of a job name. With the workload's network names (`known`) the longest matching name wins
    (job_names.split_job_name), so networks whose names end in a digit (det0 .. det7) stay apart; without
    them, the trailing-digit split of the earlier code."""
    if known:
        from job_names import split_job_name
        return split_job_name(job, known)[0]
    return job.rstrip("0123456789")


def model_of_net(nodes: dict, net: str):
    """Model of a network in the parameter file's "nodes" map: the network name itself, else the name without
    its trailing digits (one entry "det" covers det0 .. det7)."""
    m = nodes.get(net)
    return m if m is not None else nodes.get(net.rstrip("0123456789"))


class MemContext:
    """Demands per (op, combination) for one workload. `dem[i][c]` is None where the op cannot run on c or is not
    covered by the model (unknown network: zero pressure, zero sensitivity)."""

    def __init__(self, model: MemModel, ops, combos, dur, job_names, known=None):
        self.model = model
        self.known = list(known) if known else None
        nodes = model.P.get("nodes", {})
        self.n, self.n_combos = len(ops), len(combos)
        mach = model.P.get("machines")
        self.combo_cpus = [tuple(sorted(machine_cpu(m, mach) for m in c)) for c in combos]
        self.combo_kind = [machine_kind(c[0], mach) for c in combos]
        self.op_model, self.op_group = [], []
        for op in ops:
            jid = getattr(op, "job_id", None)
            job = job_names[jid] if (jid is not None and 0 <= jid < len(job_names)) else ""
            self.op_model.append(model_of_net(nodes, node_of_job(job, self.known)))
            self.op_group.append(int(getattr(op, "operation_id", 0) or 0))
        self.dur = dur
        _idx = {id(op): k for k, op in enumerate(ops)}
        _jid = [getattr(op, "job_id", None) for op in ops]
        # in-job predecessors (the walker only chains ops within a job): the producers of each op's input
        self.preds = [[_idx[id(p)] for p in (getattr(op, "predecessors", None) or [])
                       if id(p) in _idx and _jid[_idx[id(p)]] == _jid[k]] for k, op in enumerate(ops)]
        self.combo_clusters = [frozenset(model.cluster_of(c) for c in cpus) for cpus in self.combo_cpus]
        self.dem = [[None] * self.n_combos for _ in range(self.n)]
        for i in range(self.n):
            m = self.op_model[i]
            for c in range(self.n_combos):
                d = dur[i, c]
                if not np.isfinite(d):
                    continue
                if m is None:
                    self.dem[i][c] = model.demand("", 0, self.combo_kind[c], self.combo_cpus[c], d)
                else:
                    self.dem[i][c] = model.demand(m, self.op_group[i], self.combo_kind[c], self.combo_cpus[c], d)

    def local_fraction(self, i: int, c: int, start: float, placed, ledger=None) -> float:
        """Share of op i's in-job producers that ran on an L2 cluster op i would use on combination c and whose
        output is still there at `start`: less than the cluster's L2 share streamed through it since the producer
        ended (from `ledger`, if given). placed(p) -> (combination, end) of producer p, or None if not placed."""
        P = self.preds[i]
        if not P:
            return 0.0
        mine = self.combo_clusters[c]
        M = self.model
        hit = 0
        for p in P:
            pl = placed(p)
            if pl is None:
                continue
            pc, pend = pl
            shared = self.combo_clusters[pc] & mine
            if not shared:
                continue
            if ledger is not None and M.l2_mb_cluster:
                cap = M.l2_share * min(M.l2_mb_cluster.get(k, 0.0) for k in shared)
                if cap > 0 and ledger.streamed_mb(shared, pend, start) > cap:
                    continue
            hit += 1
        return hit / len(P)

    def demand_at(self, i: int, c: int, start: float, placed, ledger=None):
        """Op i's demand on combination c at `start`, producer-aware when the parameter file supports it."""
        base = self.dem[i][c]
        if base is None or not self.model.producer_aware:
            return base
        loc = self.local_fraction(i, c, start, placed, ledger)
        if loc <= 0.0:
            return base
        m = self.op_model[i]
        return self.model.demand(m or "", self.op_group[i], self.combo_kind[c], self.combo_cpus[c],
                                 float(self.dur[i, c]), local=loc)

    @classmethod
    def from_decoder_context(cls, ctx):
        wl = ctx.workload
        path = getattr(wl, "memctn_params", None) or os.environ.get("XPURT_MEMCTN")
        if not path:
            return None
        model = MemModel.from_json(path)
        return cls(model, ctx.ops, ctx.combos, ctx.dur, list(getattr(wl, "job_names", []) or []),
                   known=getattr(wl, "network_names", None))


class Ledger:
    """Committed dispatches of one decode, for contention-aware placement (see module docstring)."""

    def __init__(self, mc: MemContext):
        self.mc = mc
        self.M = mc.model
        self.items = []          # (start, end, Demand) sorted by start
        self.starts = []
        self.maxlen = 0.0        # longest committed interval: nothing that started before a - maxlen reaches a

    def _overlapping(self, a, b):
        # Committed intervals that overlap [a, b). Only those that started in [a - maxlen, b) can, so the scan
        # starts there instead of at the first committed dispatch: exact, and O(window) instead of O(schedule)
        # per query (the linear scan was 143 of 206 s of heft_edf on a 1,950-dispatch K3 table).
        j = bisect.bisect_left(self.starts, a - self.maxlen - _EPS)
        k = bisect.bisect_left(self.starts, b)
        return [it for it in self.items[j:k] if it[1] > a + _EPS]

    def stretch(self, dem, start: float, d0: float, horizon_factor: float = 4.0) -> float:
        """Duration of a dispatch of isolated duration d0 started at `start`, progressing at 1 / s(t) through the
        load of the committed dispatches (their planned intervals)."""
        if dem is None or dem.mu <= 0.0 or not self.items:
            return d0
        cand = self._overlapping(start, start + d0 * horizon_factor)
        if not cand:
            return d0
        pts = sorted({start} | {max(start, s) for s, _e, _d in cand} | {e for _s, e, _d in cand if e > start})
        cv = [(s, e, self.M.contrib(dem, d)) for s, e, d in cand]     # once per candidate, not per segment
        work, t = d0, start
        for k, a in enumerate(pts):
            b = pts[k + 1] if k + 1 < len(pts) else float("inf")
            mid = a + 1e-6
            L = sum(c for s, e, c in cv if s <= mid < e)
            s_ = self.M.slowdown_at(dem, L)
            span = b - a
            if work * s_ <= span + _EPS:
                return (a + work * s_) - start
            work -= span / s_
            t = b
        return t - start + work

    def streamed_mb(self, clusters, a: float, b: float) -> float:
        """MB the committed dispatches on any of `clusters` move through those L2s during [a, b): DRAM plus L2
        operand traffic, (p + q) GB/s x overlap ms. Used to decide whether a producer's output is still there."""
        if b <= a or not self.items:
            return 0.0
        mb = 0.0
        for s, e, d in self._overlapping(a, b):
            if d.clusters & clusters:
                mb += (d.p + d.q) * (min(e, b) - max(s, a))
        return mb

    def harm(self, dem, start: float, d: float) -> float:
        """Extra time (ms, first order) the dispatch would add to the committed dispatches it overlaps."""
        if dem is None or (dem.p <= 0.0 and dem.q <= 0.0) or not self.items:
            return 0.0
        h = 0.0
        for s, e, dj in self._overlapping(start, start + d):
            if dj.mu <= 0.0:
                continue
            ov = min(e, start + d) - max(s, start)
            if ov > 0:
                h += ov * (self.M.slowdown_at(dj, self.M.contrib(dj, dem)) - 1.0)
        return h

    def commit(self, dem, start: float, end: float):
        if dem is None or end <= start:
            return
        k = bisect.bisect_left(self.starts, start)
        self.starts.insert(k, start)
        self.items.insert(k, (start, end, dem))
        self.maxlen = max(self.maxlen, end - start)


# ------------------------------------------------------------------------------------------------ fluid re-timing
def retime(M: MemModel, cpus, T, dem, preds, gate, order_t, net, inst, deadline, H: float = 0.0, epochs: int = 1,
           planned=None, shed: bool = False, chain_instances: bool = True):
    """Re-time a table under contention.

    Per op i (one hyperperiod): cpus[i] (tuple of harts), T[i] isolated ms, dem[i] Demand, preds[i] op indices,
    gate[i] release time or None (time-triggered roots), order_t[i] planned start (per-core order), net[i] / inst[i]
    network and instance, deadline[i] absolute deadline of its instance (inf if none). With H > 0 the table is
    repeated `epochs` times (op i of epoch k: gates / deadlines + k H; per-core lists continue).
    `planned[i]` (default T) is the duration the walker's shed test uses; `shed` drops the rest of a job when
    now + sum of its remaining planned durations > deadline (k3ir mm --shed 1).

    Returns dict(start, end (arrays [epochs, n]; nan = dropped), dropped (bool array), late (bool array)).
    """
    n = len(T)
    E = max(1, epochs)
    N = n * E
    planned = T if planned is None else planned
    # per-instance chain: preds; plus instance k -> k+1 of the same network (last op of k before first of k+1)
    succ_inst_edge = {}
    if chain_instances:
        last_of, first_of = {}, {}
        # first / last op of an instance: no predecessor / successor inside the same instance (predecessors in
        # other jobs -- chain edges, XPURT_MEMCTN_EDGES -- do not count)
        for i in range(n):
            key = (net[i], inst[i])
            if not any((net[p], inst[p]) == key for p in preds[i]):
                first_of.setdefault(key, []).append(i)
        has_succ = set(p for i in range(n) for p in preds[i] if (net[p], inst[p]) == (net[i], inst[i]))
        for i in range(n):
            if i not in has_succ:
                last_of.setdefault((net[i], inst[i]), []).append(i)
        insts = {}
        for (nt, k) in set(list(first_of) + list(last_of)):
            insts.setdefault(nt, []).append(k)
        for nt, ks in insts.items():
            ks = sorted(ks)
            for a, b in zip(ks, ks[1:] + [None]):
                tgt = (nt, b) if b is not None else (nt, ks[0])
                for f in first_of.get(tgt, []):
                    succ_inst_edge.setdefault(f, []).extend((l, 0 if b is not None else 1) for l in last_of.get((nt, a), []))
    # global op ids g = k * n + i
    P = [[] for _ in range(N)]
    for k in range(E):
        for i in range(n):
            g = k * n + i
            P[g] = [k * n + p for p in preds[i]]
            for (l, off) in succ_inst_edge.get(i, []):
                kk = k - off
                if kk >= 0:
                    P[g].append(kk * n + l)
    gates = np.array([(gate[i] + k * H) if gate[i] is not None else -np.inf for k in range(E) for i in range(n)])
    dl = np.array([deadline[i] + k * H for k in range(E) for i in range(n)])
    # per-core queues ordered by (epoch, walker order key): virtual start = max(planned start, planned end of
    # same-epoch predecessors), then a topological index (ModelBlaster mm_tools.order_entries)
    import heapq
    pre0 = [list(preds[i]) + [l for (l, off) in succ_inst_edge.get(i, []) if off == 0] for i in range(n)]
    suc0 = [[] for _ in range(n)]
    indeg = [len(set(x)) for x in pre0]
    for i in range(n):
        for p in set(pre0[i]):
            suc0[p].append(i)
    ready = [(order_t[i], i) for i in range(n) if indeg[i] == 0]
    heapq.heapify(ready)
    vkey = {}
    topo = 0
    while ready:
        _, i = heapq.heappop(ready)
        vs = order_t[i]
        for p in pre0[i]:
            vs = max(vs, vkey[p][0] + planned[p])
        vkey[i] = (vs, topo)
        topo += 1
        for q in suc0[i]:
            indeg[q] -= 1
            if indeg[q] == 0:
                heapq.heappush(ready, (order_t[q], q))
    for i in range(n):                      # cycle guard: fall back to the planned start
        vkey.setdefault(i, (order_t[i], n + i))
    queues = {}
    for k in range(E):
        for i in sorted(range(n), key=lambda j: vkey[j]):
            for c in cpus[i]:
                queues.setdefault(c, []).append(k * n + i)
    head = {c: 0 for c in queues}
    done = np.zeros(N, dtype=bool)
    dropped = np.zeros(N, dtype=bool)
    start = np.full(N, np.nan)
    end = np.full(N, np.nan)
    rem = np.zeros(N)
    running = []
    job_dropped = set()
    # remaining planned work of a job from op i on (chain order within the instance)
    job_ops = {}
    for i in range(n):
        job_ops.setdefault((net[i], inst[i]), []).append(i)
    rem_plan = np.zeros(n)
    for key, lst in job_ops.items():
        lst.sort(key=lambda j: (order_t[j], j))
        acc = 0.0
        for j in reversed(lst):
            acc += planned[j]
            rem_plan[j] = acc
    now = 0.0 if not np.isfinite(gates).any() else min(0.0, float(np.nanmin(np.where(np.isfinite(gates), gates, np.inf))))
    total = N
    nfin = 0
    guard = 0

    def at_head(g):
        i = g % n
        return all(queues[c][head[c]] == g if head[c] < len(queues[c]) else False for c in cpus[i])

    def finish(g, t, drop=False):
        nonlocal nfin
        done[g] = True
        end[g] = t
        if drop:
            dropped[g] = True
        for c in cpus[g % n]:
            head[c] += 1
        nfin += 1

    while nfin < total and guard < 50 * N + 1000:
        guard += 1
        # start everything startable now (repeat: zero-time drops can unblock more)
        progressed = True
        while progressed:
            progressed = False
            cands = {queues[c][head[c]] for c in queues if head[c] < len(queues[c])}
            for g in sorted(cands):
                if done[g] or not np.isnan(start[g]) or not at_head(g):
                    continue
                if not all(done[p] for p in P[g]):
                    continue
                if gates[g] > now + _EPS:
                    continue
                i = g % n
                jk = (g // n, net[i], inst[i])
                start[g] = now
                if jk in job_dropped:
                    finish(g, now, drop=True); progressed = True
                    continue
                if shed and np.isfinite(dl[g]) and now + rem_plan[i] > dl[g] + _EPS:
                    job_dropped.add(jk)
                    finish(g, now, drop=True); progressed = True
                    continue
                rem[g] = T[i]
                running.append(g)
        if nfin >= total:
            break
        # next gate among blocked-by-gate heads
        next_gate = np.inf
        cands = {queues[c][head[c]] for c in queues if head[c] < len(queues[c])}
        for g in cands:
            if np.isnan(start[g]) and at_head(g) and all(done[p] for p in P[g]) and gates[g] > now:
                next_gate = min(next_gate, gates[g])
        if not running:
            if not np.isfinite(next_gate):
                break                       # nothing can ever start (should not happen)
            now = next_gate
            continue
        s = np.empty(len(running))
        for a, g in enumerate(running):
            dg = dem[g % n]
            if dg is None or dg.mu <= 0.0:
                s[a] = 1.0
                continue
            L = 0.0
            for h in running:
                if h != g and dem[h % n] is not None:
                    L += M.contrib(dg, dem[h % n])
            s[a] = M.slowdown_at(dg, L)
        r = np.array([rem[g] for g in running])
        tf = r * s
        dt = float(tf.min())
        if next_gate - now < dt:
            dt = next_gate - now
        now += dt
        still = []
        for a, g in enumerate(running):
            rem[g] -= dt / s[a]
            if rem[g] <= 1e-7 * max(1.0, T[g % n]):
                finish(g, now)
            else:
                still.append(g)
        running = still
    start = start.reshape(E, n)
    end = end.reshape(E, n)
    dropped = dropped.reshape(E, n)
    late = (end > dl.reshape(E, n) + 1e-6) & ~dropped
    return dict(start=start, end=end, dropped=dropped, late=late)


def instance_outcomes(res, net, inst, periodic, epochs_used=None):
    """(late instances, dropped instances, total lateness ms) over the given epochs (default: all)."""
    E = res["end"].shape[0]
    ks = range(E) if epochs_used is None else epochs_used
    late, drop, lat = set(), set(), 0.0
    for k in ks:
        for i in range(res["end"].shape[1]):
            if not periodic[i]:
                continue
            key = (k, net[i], inst[i])
            if res["dropped"][k, i]:
                drop.add(key)
            elif res["late"][k, i]:
                late.add(key)
    return len(late - drop), len(drop), lat


def retime_decoded(ctx, mc: MemContext, t, alpha, H: float = 0.0, epochs: int = 2, shed: bool = True,
                   planned=None, tail: bool = False):
    """`retime` on a decoder result (t, alpha) of DecoderContext ctx."""
    combo = np.argmax(alpha, axis=1)
    n = ctx.n
    cpus = [mc.combo_cpus[int(combo[i])] for i in range(n)]
    T = np.array([ctx.dur[i, int(combo[i])] for i in range(n)])
    T = np.where(np.isfinite(T), T, 0.0)
    if tail:
        T = T * np.array([mc.model.tail(mc.op_model[i] or "", mc.combo_kind[int(combo[i])]) for i in range(n)])
    dem = [mc.dem[i][int(combo[i])] for i in range(n)]
    if mc.model.producer_aware:
        # producer-aware reads on the finished table: producers where the table put them, eviction judged from
        # the table's own traffic
        led = Ledger(mc)
        for i in range(n):
            if dem[i] is not None and T[i] > 0:
                led.commit(dem[i], float(t[i]), float(t[i]) + float(T[i]))
        placed = lambda p: (int(combo[p]), float(t[p]) + float(T[p]))  # noqa: E731
        dem = [mc.demand_at(i, int(combo[i]), float(t[i]), placed, led) for i in range(n)]
    # the walker keeps only the chain inside a job (no data edges between nodes); a job's first group is gated.
    # XPURT_MEMCTN_EDGES=1: the table also keeps the workload's edges between jobs (same-instance predecessors of
    # a chain, as the hw-suite K3 tables: tools/k3kit.py table), and a job's first group is gated at its table
    # start AND waits for them.
    jid = [getattr(op, "job_id", None) for op in ctx.ops]
    edges = os.environ.get("XPURT_MEMCTN_EDGES", "0") == "1"
    root = [not any(jid[p] == jid[i] for p in ctx.pred[i]) for i in range(n)]
    preds = [[p for p in ctx.pred[i] if edges or jid[p] == jid[i]] for i in range(n)]
    gate = [float(t[i]) if root[i] else None for i in range(n)]
    nets = [node_of_job(ctx.workload.job_names[op.job_id], mc.known) if getattr(op, "job_id", None) is not None else str(i)
            for i, op in enumerate(ctx.ops)]
    insts = [op.job_id if getattr(op, "job_id", None) is not None else i for i, op in enumerate(ctx.ops)]
    res = retime(mc.model, cpus, T, dem, preds, gate, np.asarray(t, dtype=float), nets, insts,
                 ctx.max_end, H=H, epochs=epochs, planned=planned, shed=shed)
    return res, nets, insts
