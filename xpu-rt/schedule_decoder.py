"""Serial schedule generation scheme (SGS) shared by every search-based solver.

The greedy pickers in `greedy_scheduler` each hard-code their own priority
rule *and* their own placement loop, so a new rule means a new copy of the
placement logic. Everything in here separates the two:

    (priority key per op, machine-combination choice per op)  ->  (t, alpha)

`decode` walks the ops in priority order and places each one at the earliest
feasible start on its chosen combination, respecting data dependencies plus
transfer cost, machine-combination conflicts, and periodic `min_start_t`
windows. Placement is *insertion-based*: an op may drop into an idle gap left
by an earlier placement rather than only appending to the end of a lane, which
is what lets a search over priorities actually explore anything.

That makes the encoding a "random key" representation in the RCPSP sense
(Bean 1994; Kolisch & Hartmann's SGS comparison), so any optimiser that can
propose real-valued vectors — particle swarm, GA, simulated annealing — can
drive it without knowing anything about scheduling.
"""

from __future__ import annotations

import os

import bisect

import numpy as np

_EPS = 1e-9


def _price_vector(price, n: int):
    """None, or a length-n float array. A scalar applies to every op; 0 (or an
    all-zero vector) is None, which is the unpriced code path exactly."""
    if price is None:
        return None
    if isinstance(price, str):
        raise ValueError(
            f"core-time price {price!r} is a policy, not a price: resolve it with "
            f"metaheuristics.heft_schedule / heft_edf_schedule")
    arr = np.asarray(price, dtype=float)
    if arr.ndim == 0:
        arr = np.full(n, float(arr))
    if arr.shape != (n,):
        raise ValueError(f"core-time price has shape {arr.shape}, expected ({n},)")
    if np.any(arr < 0) or not np.all(np.isfinite(arr)):
        raise ValueError("core-time price must be finite and non-negative")
    return arr if np.any(arr > 0) else None


class DecoderContext:
    """Immutable, workload-derived tables the decoder needs.

    Built once and reused across the thousands of decodes a metaheuristic
    performs; rebuilding per evaluation dominated the runtime otherwise.
    """

    def __init__(self, workload):
        self.workload = workload
        self.ops = workload.operations
        self.n = len(self.ops)
        self.machines = workload.machines
        self.combos = workload.get_machine_combinations()
        self.n_combos = len(self.combos)
        self.transfer = workload.get_transfer_times()

        idx = {id(op): i for i, op in enumerate(self.ops)}
        self.pred = [[idx[id(p)] for p in op.predecessors if id(p) in idx]
                     for op in self.ops]
        self.succ = [[] for _ in range(self.n)]
        for i, preds in enumerate(self.pred):
            for p in preds:
                self.succ[p].append(i)

        # durations[i, c]; +inf marks a combination the op cannot use.
        self.dur = np.full((self.n, self.n_combos), np.inf)
        for i, op in enumerate(self.ops):
            for c in range(self.n_combos):
                try:
                    self.dur[i, c] = float(
                        op.get_duration_for_combination(c, self.combos, self.machines))
                except Exception:
                    pass
        finite = np.where(np.isfinite(self.dur), self.dur, np.inf)
        self.min_dur = np.min(np.where(finite > 0, finite, np.inf), axis=1)
        self.min_dur[~np.isfinite(self.min_dur)] = 0.0

        # Which combinations conflict (share a machine), and the first machine
        # of each combination, for transfer-time lookups.
        self.conflict = [[workload.combinations_overlap(a, b)
                          for b in range(self.n_combos)]
                         for a in range(self.n_combos)]
        self.first_machine = [self.machines.index(self.combos[c][0])
                              for c in range(self.n_combos)]

        self.min_start = np.array(
            [float(op.min_start_t) if op.min_start_t is not None else 0.0
             for op in self.ops])
        self.max_end = np.array(
            [float(op.max_end_t) if op.max_end_t is not None else np.inf
             for op in self.ops])
        self.periodic = np.array([op.max_end_t is not None for op in self.ops])

        self.topo = self._topological_order()

        # Price of core time (see `decode`). The POLICY travels on the workload
        # as `core_time_price` -- None, a number, or "auto" -- so it reaches
        # every decode without a global; `price` is the per-op vector `decode`
        # uses when it is not handed one. "auto" leaves it None until
        # `metaheuristics` has resolved a level.
        self.core_time_price = getattr(workload, "core_time_price", None)
        self.price = (None if isinstance(self.core_time_price, str)
                      else _price_vector(self.core_time_price, self.n))
        # core_excess[i, c] = len(c) * dur[i, c] - min over c' of the same: the
        # core time combination c burns beyond the cheapest way to run op i.
        width = np.array([len(c) for c in self.combos], dtype=float)
        core_ms = np.where(np.isfinite(self.dur), self.dur * width[None, :], np.inf)
        floor = core_ms.min(axis=1) if self.n_combos else np.zeros(self.n)
        floor = np.where(np.isfinite(floor), floor, 0.0)
        self.core_ms = core_ms
        self.core_excess = core_ms - floor[:, None]

        # F5 release-overrun guard (2026-11-26). A dispatch with no predecessor
        # is released by time; if the non-preemptible entry placed just before
        # it on a core overruns its planned duration by the factor
        # `release_margin`, the release waits. Candidates are scored with that
        # expected blocking added (see `_release_block`). 0 = off (default):
        # the decode is then the earlier one exactly. Set by
        # XPURT_RELEASE_OVERRUN_MARGIN or workload.release_overrun_margin.
        _m = getattr(workload, "release_overrun_margin", None)
        if _m is None:
            _m = os.environ.get("XPURT_RELEASE_OVERRUN_MARGIN") or 0.0
        self.release_margin = float(_m)
        if not (self.release_margin >= 0.0 and np.isfinite(self.release_margin)):
            raise ValueError("release overrun margin must be finite and >= 0")
        self.is_root = np.array([len(p) == 0 for p in self.pred])

        # G2 hyperperiod wrap-around (2026-11-26): with a hyperperiod H the
        # table repeats; work placed past H occupies its core at the start of
        # the next cycle. decode() then runs twice or three times, seeding each
        # pass with the previous pass's overflow folded to [0, e - H] (and,
        # with F5 on, with a zero-length marker so a root at the start of the
        # cycle sees the overrun exposure of the chain that crosses H).
        # XPURT_WRAP_HYPER_MS or workload.wrap_hyper_ms; 0/None = off.
        _w = getattr(workload, "wrap_hyper_ms", None)
        if _w is None:
            _w = os.environ.get("XPURT_WRAP_HYPER_MS") or 0.0
        self.wrap_H = float(_w)

        # G3 A100 L2 co-location price (2026-11-26): a large-weight dispatch
        # placed on a core of an L2 cluster while k-1 other large-weight
        # dispatches overlap it in that cluster runs f(k) times longer, with
        # f(k) = 1 + slope * (k - 1), capped at f(cluster size); slope 0.9 from
        # 3.7x for four co-running 0.9 MB-weight convolutions in one A100
        # cluster (k3_eval tables/corun/corun.txt, a1 vs a4). Off unless
        # XPURT_L2_WEIGHTS names a JSON {model: {dispatch_id: weight_bytes}}.
        self.l2 = None
        _wf = getattr(workload, "l2_weights_path", None) or os.environ.get("XPURT_L2_WEIGHTS")
        if _wf:
            import json as _json, re as _re
            wmap = _json.load(open(_wf))
            prefix = os.environ.get("XPURT_L2_KIND_PREFIX", "CPU_E#")
            csize = int(os.environ.get("XPURT_L2_CLUSTER", "4"))
            thr = float(os.environ.get("XPURT_L2_THRESHOLD_BYTES", str(256 * 1024)))
            slope = float(os.environ.get("XPURT_L2_SLOPE", "0.9"))
            names = list(getattr(workload, "job_names", []) or [])
            bases = sorted(wmap, key=len, reverse=True)
            large = np.zeros(self.n, dtype=bool)
            for i, op in enumerate(self.ops):
                jid = getattr(op, "job_id", None)
                job = names[jid] if (jid is not None and 0 <= jid < len(names)) else ""
                base = next((b for b in bases if job.lower().startswith(b.lower())), None)
                did = getattr(op, "operation_id", None)
                if base is not None and did is not None:
                    large[i] = float(wmap[base].get(str(did), 0)) >= thr
            cluster_of = {}
            for m in self.machines:
                if m.startswith(prefix):
                    cluster_of[m] = int(m[len(prefix):]) // csize
            combo_cluster = []
            for c in range(self.n_combos):
                cl = {cluster_of.get(m) for m in self.combos[c]}
                combo_cluster.append(next(iter(cl)) if len(cl) == 1 and None not in cl else None)
            self.l2 = dict(large=large, combo_cluster=combo_cluster, slope=slope, cap=1.0 + slope * (csize - 1))

        # Shared-memory contention model (xpurt_memctn, 2026-11-27): with XPURT_MEMCTN (or
        # workload.memctn_params) naming a calibrated memctn parameter file, every candidate placement is
        # costed through a Ledger of the committed dispatches (memctn_sched): its duration is integrated
        # through their load (time-varying effective cost) and `mem_lambda` x the extra time it would add to
        # them is added to its score. Off (None) by default: the decode is then the earlier one exactly.
        self.mem = None
        if getattr(workload, "memctn_params", None) or os.environ.get("XPURT_MEMCTN"):
            from memctn_sched import MemContext
            self.mem = MemContext.from_decoder_context(self)
            # walker gate: the first dispatch of a job (no predecessor inside its own job) is time-released
            _jid = [getattr(op, "job_id", None) for op in self.ops]
            self.mem_root = np.array([not any(_jid[p] == _jid[i] for p in self.pred[i]) for i in range(self.n)])
        self.mem_lambda = float(getattr(workload, "memctn_lambda", None)
                                or os.environ.get("XPURT_MEMCTN_LAMBDA") or 1.0)

    def _topological_order(self) -> list[int]:
        indeg = [len(p) for p in self.pred]
        stack = [i for i in range(self.n) if indeg[i] == 0]
        out = []
        while stack:
            u = stack.pop()
            out.append(u)
            for v in self.succ[u]:
                indeg[v] -= 1
                if indeg[v] == 0:
                    stack.append(v)
        if len(out) != self.n:            # cycle: fall back to input order
            return list(range(self.n))
        return out

    def upward_rank(self) -> np.ndarray:
        """HEFT's upward rank: the longest path from each op to a sink, using
        mean duration across usable combinations. Ops on the critical path get
        the largest values and so are scheduled first."""
        mean = np.where(np.isfinite(self.dur), self.dur, np.nan)
        with np.errstate(invalid="ignore"):
            avg = np.nanmean(mean, axis=1)
        avg = np.nan_to_num(avg, nan=0.0)
        rank = np.zeros(self.n)
        for u in reversed(self.topo):
            best = 0.0
            for v in self.succ[u]:
                if rank[v] > best:
                    best = rank[v]
            rank[u] = avg[u] + best
        return rank


def decode(ctx: DecoderContext, priority: np.ndarray,
           combo_choice: np.ndarray | None = None,
           insertion: bool = True,
           price=None, mem_lambda=None) -> tuple[np.ndarray, np.ndarray]:
    """See `_decode_once`. With G2 on (ctx.wrap_H > 0) the decode is repeated
    with the previous pass's overflow past the hyperperiod folded to the start
    of the cycle on the same combination (at most three passes; stops when the
    overflow set does not change)."""
    t, alpha, info = _decode_once(ctx, priority, combo_choice, insertion, price, None, mem_lambda)
    ctx._last_deff = info["deff"]
    if ctx.wrap_H <= 0.0:
        return t, alpha
    H = ctx.wrap_H
    prev = None
    for _ in range(2):
        pre = []
        for i in range(ctx.n):
            c = int(np.argmax(alpha[i]))
            s0 = float(t[i]); e0 = s0 + float(info["deff"][i])
            r = float(info["rel"][i])
            stretched = (r + (1.0 + ctx.release_margin) * (e0 - r)) if ctx.release_margin > 0 else e0
            if e0 > H + _EPS:
                pre.append((c, max(0.0, s0 - H), e0 - H, r - H))
            elif stretched > H + _EPS:
                pre.append((c, s0 - H, e0 - H, r - H))       # marker before 0: F5 sees it
        key = sorted((c, round(a, 6), round(b, 6)) for c, a, b, _r in pre)
        if key == prev:
            break
        prev = key
        t, alpha, info = _decode_once(ctx, priority, combo_choice, insertion, price, pre, mem_lambda)
        ctx._last_deff = info["deff"]
    return t, alpha


def _decode_once(ctx: DecoderContext, priority: np.ndarray,
                 combo_choice: np.ndarray | None,
                 insertion: bool,
                 price, prebusy, mem_lambda=None):
    """Turn (priority, combination choice) into a concrete schedule.

    `combo_choice[i] < 0` (or a None vector) means "pick the combination that
    finishes this op earliest given what is already placed" — the HEFT rule.
    Otherwise the given combination is used, which is what lets a search
    optimise placement as well as ordering.

    `price` puts a price on core time. Earliest finish alone treats the helper
    cores of a wide combination as free, so a width-8 placement wins whenever
    it finishes any earlier at all, however much core time it burns. With a
    price the combination chosen for op i minimises

        finish + price[i] * (core_ms(i, c) - min over c' of core_ms(i, c'))

    where core_ms(i, c) = len(combination c) * dur[i, c] over the combinations
    the op can use: a millisecond of finish time is traded against `price`
    milliseconds of extra core time. It is a scalar (every op) or a length-n
    vector; None falls back to the context's own (`ctx.price`, from the
    workload's `core_time_price`), and None or 0 there is the earliest-finish
    rule exactly, tie-breaks included.
    """
    n, n_combos = ctx.n, ctx.n_combos
    pvec = ctx.price if price is None else _price_vector(price, n)
    t = np.zeros(n)
    alpha = np.zeros((n, n_combos))
    chosen = np.full(n, -1, dtype=int)
    # busy[c] holds (start, end) intervals already committed on combination c,
    # kept sorted so the gap scan below is a single pass.
    busy: list[list[tuple[float, float]]] = _Busy([] for _ in range(n_combos))
    # F5: release time of the chain each placed interval belongs to (the
    # earliest release among its op's ancestors), keyed by (combo, start, end).
    rel = np.zeros(n)
    deff = np.zeros(n)                    # committed duration (G3 may inflate)
    chain_rel: dict = {} if ctx.release_margin > 0.0 else None
    l2 = ctx.l2
    l2_busy: dict = {}                    # cluster -> [(start, end)] of large-weight ops
    ledger = None
    if ctx.mem is not None and os.environ.get("XPURT_MEMCTN_LEDGER", "1") != "0":
        from memctn_sched import Ledger
        ledger = Ledger(ctx.mem)
        lam = ctx.mem_lambda if mem_lambda is None else float(mem_lambda)
    for (c0, a0, b0, r0) in (prebusy or []):   # G2: previous cycle's overflow
        if b0 > a0:
            _commit(ctx, busy, c0, a0, b0)
        if chain_rel is not None:
            if b0 <= a0:
                _commit(ctx, busy, c0, a0, a0)   # zero-length marker for F5
            chain_rel[(c0, a0, b0 if b0 > a0 else a0)] = r0

    order = _priority_order(ctx, priority)

    def placed(p):                        # producer-aware reads: where and until when producer p ran
        return (chosen[p], t[p] + deff[p]) if chosen[p] >= 0 else None

    for i in order:
        pred_ready = 0.0
        for p in ctx.pred[i]:
            end = t[p] + deff[p]
            pred_ready = max(pred_ready, end)
        floor_base = max(pred_ready, ctx.min_start[i])

        best = None                       # (score, combo, start)
        p_i = 0.0 if pvec is None else float(pvec[i])
        candidates = (range(n_combos) if combo_choice is None or combo_choice[i] < 0
                      else [int(combo_choice[i]) % n_combos])
        for c in candidates:
            d = ctx.dur[i, c]
            if not np.isfinite(d):
                continue
            floor = floor_base
            for p in ctx.pred[i]:
                pc = chosen[p]
                floor = max(floor, t[p] + deff[p]
                            + ctx.transfer[ctx.first_machine[pc], ctx.first_machine[c]])
            start = _earliest_slot(ctx, busy, c, floor, d, insertion)
            harm = 0.0
            if ledger is not None:
                d, start, harm = _mem_place(ctx, ledger, busy, i, c, start, d, insertion, lam, placed)
            if l2 is not None and l2["large"][i] and l2["combo_cluster"][c] is not None:
                k = 1 + sum(1 for (a1, b1) in l2_busy.get(l2["combo_cluster"][c], ())
                            if a1 < start + d - _EPS and b1 > start + _EPS)
                d = d * min(1.0 + l2["slope"] * (k - 1), l2["cap"])
            finish = start + d
            # An unpriced op keeps the bare finish time, so the unpriced path
            # is the old comparison bit for bit.
            score = finish if p_i == 0.0 else finish + p_i * ctx.core_excess[i, c]
            if harm:
                score += lam * harm
            if chain_rel is not None and ctx.is_root[i]:
                score += _release_block(ctx, busy, c, start, chain_rel)
            if best is None or score < best[0]:
                best = (score, c, start, d)

        if best is None:                  # no usable combination; force one
            c = 0
            d = ctx.dur[i, c] if np.isfinite(ctx.dur[i, c]) else 0.0
            best = (floor_base + d, c, floor_base, d)

        _, c, start, d = best
        t[i] = start
        chosen[i] = c
        alpha[i, c] = 1.0
        deff[i] = d if np.isfinite(d) else 0.0
        rel[i] = (ctx.min_start[i] if not ctx.pred[i]
                  else min(rel[p] for p in ctx.pred[i]))
        if l2 is not None and l2["large"][i] and l2["combo_cluster"][c] is not None and np.isfinite(d):
            l2_busy.setdefault(l2["combo_cluster"][c], []).append((start, start + d))
        if ledger is not None and np.isfinite(d) and d > 0:
            ledger.commit(ctx.mem.demand_at(i, c, start, placed, ledger), start, start + d)
        if np.isfinite(d) and d > 0:
            _commit(ctx, busy, c, start, start + d)
            if chain_rel is not None:
                chain_rel[(c, start, start + d)] = rel[i]

    return t, alpha, dict(rel=rel, deff=deff)


def _mem_place(ctx, ledger, busy, i, c, start, d0, insertion, lam, placed=None):
    """Contention-aware placement of op i on combination c from its earliest slot `start`: the duration is
    integrated through the committed load (re-slotted if it no longer fits the gap, at most 3 times), and the
    harm to the committed dispatches is returned. A time-released root (no predecessor) may also start at the
    end of a committed dispatch it would hurt, if that is better by finish + lam * harm (phase alignment: the
    walker gates roots at their table start, so a delayed root start is enforced at run time)."""
    dem = (ctx.mem.demand_at(i, c, start, placed, ledger) if placed is not None else ctx.mem.dem[i][c])
    if dem is None:
        return d0, start, 0.0

    def at(s0):
        st, d = s0, d0
        for _ in range(3):
            d = ledger.stretch(dem, st, d0)
            s2 = _earliest_slot(ctx, busy, c, st, d, insertion)
            if s2 <= st + _EPS:
                break
            st = s2
        return st, d, ledger.harm(dem, st, d)

    st, d, h = at(start)
    if lam > 0.0 and h > 0.0 and ctx.mem_root[i] and np.isfinite(ctx.max_end[i]):
        best = (st + d + lam * h, st, d, h)
        ends = sorted({e for s_, e, dj in ledger._overlapping(st, st + d) if e > st + _EPS})[:3]
        for e in ends:
            s1, d1, h1 = at(e)
            if s1 + d1 > ctx.max_end[i] + _EPS:
                continue
            sc = s1 + d1 + lam * h1
            if sc < best[0] - _EPS:
                best = (sc, s1, d1, h1)
        _, st, d, h = best
    return d, st, h


def _priority_order(ctx: DecoderContext, priority: np.ndarray) -> list[int]:
    """Precedence-feasible order, highest priority first among ready ops.

    A raw sort by priority would place ops before their predecessors; this
    walks the DAG so the order is always feasible and the priority vector only
    decides between ops that are *simultaneously* eligible.
    """
    indeg = [len(p) for p in ctx.pred]
    ready = [i for i in range(ctx.n) if indeg[i] == 0]
    order = []
    while ready:
        # argmax over the small ready set beats maintaining a heap here.
        pick = max(range(len(ready)), key=lambda k: priority[ready[k]])
        u = ready.pop(pick)
        order.append(u)
        for v in ctx.succ[u]:
            indeg[v] -= 1
            if indeg[v] == 0:
                ready.append(v)
    if len(order) != ctx.n:               # cycle: append the stragglers
        order.extend(i for i in range(ctx.n) if i not in set(order))
    return order


class _Busy(list):
    """busy[c] lists, plus the longest interval committed so far (`maxd`, kept by _commit): an interval starting
    before `after - maxd` ends before `after` and cannot affect a slot search from `after`."""
    maxd = None


def _earliest_slot(ctx: DecoderContext, busy, combo: int, after: float,
                   duration: float, insertion: bool) -> float:
    """Earliest start >= `after` on `combo` where `duration` fits without
    overlapping anything already placed on a conflicting combination."""
    intervals = []
    D = getattr(busy, "maxd", None)
    for c2 in range(ctx.n_combos):
        if ctx.conflict[combo][c2]:
            lst = busy[c2]
            if D is not None and lst:
                # skip the intervals that end before `after` (sorted by start; exact: the scan below skips them)
                intervals.extend(lst[bisect.bisect_left(lst, (after - D - 1.0,)):])
            else:
                intervals.extend(lst)
    if not intervals:
        return after
    intervals.sort()
    if not insertion:
        return max(after, max(e for _s, e in intervals))
    cur = after
    for s, e in intervals:
        if e <= cur + _EPS:
            continue
        if s >= cur + duration - _EPS:
            return cur
        cur = max(cur, e)
    return cur


def _release_block(ctx: DecoderContext, busy, combo: int, start: float,
                   chain_rel: dict) -> float:
    """Blocking a time-released dispatch starting at `start` on `combo` sees
    when everything runs `margin` longer than planned: the latest interval
    (s, e) placed before `start` on a conflicting combination belongs to a
    chain released at r, and under a uniform overrun its end moves to
    r + (1 + margin) * (e - r) at most (the chain's whole planned span from
    its release stretched). The part of that beyond `start` is the delay."""
    worst = 0.0
    for c2 in range(ctx.n_combos):
        if not ctx.conflict[combo][c2]:
            continue
        prev = None
        for s, e in busy[c2]:            # sorted by start
            if s < start - _EPS:
                prev = (s, e)
            else:
                break
        if prev is not None:
            s, e = prev
            r = chain_rel.get((c2, s, e), s)
            worst = max(worst, r + (1.0 + ctx.release_margin) * (e - r) - start)
    return worst


def _commit(ctx: DecoderContext, busy, combo: int, start: float, end: float) -> None:
    lst = busy[combo]
    k = 0
    while k < len(lst) and lst[k][0] < start:
        k += 1
    lst.insert(k, (start, end))
    if isinstance(busy, _Busy):
        busy.maxd = max(busy.maxd or 0.0, end - start)


def evaluate(ctx: DecoderContext, t: np.ndarray, alpha: np.ndarray,
             restrict_to_nonperiodic: bool = True) -> tuple[float, int, float]:
    """(objective makespan, missed periodic windows, all-operations end).

    The objective mirrors the rest of the pipeline: when periodic ops have
    their own windows, the makespan being minimised is the non-periodic one.
    """
    combo = np.argmax(alpha, axis=1)
    finish = t + ctx.dur[np.arange(ctx.n), combo]
    finish = np.where(np.isfinite(finish), finish, t)
    all_end = float(finish.max()) if ctx.n else 0.0
    misses = int(np.sum(finish > ctx.max_end + 1e-6))
    if restrict_to_nonperiodic and np.any(~ctx.periodic):
        obj = float(finish[~ctx.periodic].max())
    else:
        obj = all_end
    return obj, misses, all_end
