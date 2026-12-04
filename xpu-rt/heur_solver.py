"""Rule-based structure solver (opt-in: --solver heur | heur+cpsat; 2026-12-04).

A deterministic replacement for the agent solver's LLM step (agent_solver.py): the same structure proposals (team per
network / instance / op-group range, rotations, short choice lists, windows), produced by rules mined from the agent's
K1 transcripts (heur_solver INSIGHTS.md maps each rule to the agent behaviour), then timed by the same structure-fixed
CP-SAT subsolve and checked by the same checker (agent_solver.check: overlap, windows, group order, frame edges, per-hart
cap, planned misses and, with XPURT_PAIR_FACTORS, k1-gran's measured pairwise co-run replay).

Roles are read from the data, never from network names:
  fast    periodic network (>= 4 instances) whose cheapest single-hart time is > FILL_FRAC of its window: gets a
          dedicated team (the narrowest that fits its window), optionally a second team it moves to while a long job
          takes the first one ("migration"), and an overflow team for a few instances when its team passes the cap;
  filler  periodic network whose single-hart time is <= FILL_FRAC of its window: a short choice of single harts per
          instance, the harts with the most free time inside that instance's window;
  long    network with < 4 instances: one fixed team per instance (no fragments, no 8-wide team), placed on a block
          timeline in release / frame-edge order.
The generator enumerates fast placements x long-job teams by depth-first search over the block timeline (exact list
schedule of whole long jobs, frame edges, migrations), prunes on the per-hart cap and on window ends (inflated by the
measured co-run factors of the co-runners that overlap, when a factor table is set), ranks the complete structures,
and subsolves the best ones in fixed-order batches (one CP-SAT worker each, deterministic-time limit) until one passes
the checker. Everything is deterministic: same spec + same settings -> same table.

`heur` returns the best structure's table; `heur+cpsat` hands it to the regular CP-SAT path as a hint (as agent+cpsat)
and runs the regular path where no structure passes. Sound bounds (frame-edge chain vs window, window-aware hart time vs
n_harts x cap x H) skip a ladder step without solving.

Configuration (environment; every setting is deterministic: same spec + settings -> same table, on any host):
  XPURT_HEUR_K          structures subsolved at most per ladder step (default 16; 1 = the rule generator's top pick)
  XPURT_HEUR_BATCH      subsolves run at once (default 4; the table does not depend on it, only the wall time does;
                        threads used = BATCH x the setting's subw)
  XPURT_HEUR_PORTFOLIO  JSON list of subsolve settings tried per structure, each {"det": deterministic time,
                        "subw": CP-SAT subsolvers, "interleave": bool, "satp": {extra CP-SAT parameters}}; default
                        DEFAULT_PORTFOLIO (interleaved 4-subsolver search + FIXED_SEARCH, det 5 each)
  XPURT_HEUR_DET / _SUBW / _INTERLEAVE / _SATP   a single setting instead of the portfolio (any of them set)
  XPURT_HEUR_REPAIR     co-run repair: best pair-late structures re-timed per round (default 4; 0 = off)
  XPURT_HEUR_REPAIR_ROUNDS  repair rounds (default 2)
  XPURT_HEUR_LEAVES     complete structures kept from the search (default 4000)
  XPURT_HEUR_COMBOS     fast-home / migration combinations enumerated at most (default 2000; memory and time bound)
  XPURT_HEUR_NODES      search node budget per ladder step (default 300000)
  XPURT_HEUR_FALLBACK   heur+cpsat at a step without a passing structure: cpsat (default) | none
  XPURT_HEUR_LIST_OPS   above this many ops (default 20000) structures are timed by list_time() (ASAP) instead of
                        the CP-SAT subsolve, unless XPURT_HEUR_PORTFOLIO is set (it may contain {"list": true})
  XPURT_HEUR_FILL_FREE  set: filler choice lists keep only harts with free time in the window when any exist
  XPURT_HEUR_SYM        0: keep symmetric twin structures in rank order (default 1: twins after all distinct shapes)
  XPURT_HEUR_SLACK      window slack factor on long-job ends (default 0.01 of the window)
  XPURT_HEUR_DUMP       directory: pickle every ladder step's (workload, spec) for offline work
  XPURT_HEUR_LOG        directory for per-step records (steps.jsonl)
"""
from __future__ import annotations

import collections
import concurrent.futures
import itertools
import json
import os
import pickle
import subprocess
import tempfile
import time

import numpy as np

import agent_solver as A

SCALE = 1000
REJ = collections.Counter()     # finish() rejection reasons (diagnostics)
# default subsolve settings (K1 grid g3, 2026-12-04): the interleaved 4-subsolver search and the fixed-order search
# (FIXED_SEARCH) each miss structures the other times correctly (V dp vs V pipe); both are deterministic
DEFAULT_PORTFOLIO = ({"det": 5.0, "subw": 4, "interleave": True},
                     {"det": 5.0, "subw": 1, "satp": {"search_branching": "FIXED_SEARCH"}})
FILL_FRAC = 0.25          # filler: cheapest single-hart time <= this fraction of the window
FEW = 4                   # long: fewer instances than this
OVL = 0.3                 # pair_factors.OVL: a co-runner counts when it overlaps >= 30 % of the victim


def _env(k, d=None):
    v = os.environ.get(k)
    return d if v in (None, "") else v


# ------------------------------------------------------------------------------------------------ model
class Model:
    """roles, per-team whole-instance times, frame edges, pair-factor table for one ladder step"""

    def __init__(self, P, table=None):
        c = P.ctx
        self.P, self.c, self.H, self.cap = P, c, P.H, P.cap
        self.capH = P.cap * P.H
        self.harts = [frozenset(A._hart(m) for m in cb) for cb in c.combos]
        self.width = [len(h) for h in self.harts]
        self.NH = P.n_harts
        # clusters from the data: the widest teams that are not the all-hart team, made disjoint (K1: 0123 | 4567;
        # K3 device model: X100 0-7 | A100 8-15); a team inside one cluster is that cluster's, else cross-cluster "X"
        allh = frozenset(range(self.NH))
        wide = sorted({h for h in self.harts if h != allh}, key=lambda h: (-len(h), sorted(h)))
        self.clusters = []
        for h in wide:
            if not any(h & c_ for c_ in self.clusters):
                self.clusters.append(h)
        for x in range(self.NH):                      # a hart in no team of its own cluster: its own cluster
            if not any(x in c_ for c_ in self.clusters):
                self.clusters.append(frozenset([x]))
        self.cl_of = {x: i for i, c_ in enumerate(self.clusters) for x in c_}
        self.clu = [self.cl_of[min(h)] if len({self.cl_of[x] for x in h}) == 1 else "X" for h in self.harts]
        self.csize = max(len(c_) for c_ in self.clusters)
        self.table = table
        self.stu_margin = float(_env("XPURT_PAIR_STU_MARGIN_MS", "3")) if table else 0.0
        self.nets = collections.OrderedDict()
        for net, insts in P.by_net.items():
            j0 = insts[min(insts)]
            ops = P.jobs[j0]["ops"]
            ok = [k for k in range(c.n_combos) if all(k in P.usable[i] for i in ops)]
            dur = {k: float(np.sum(c.dur[ops, k])) for k in ok}
            v = P.nets[net]
            per = float(v.get("period") or P.H)
            W = float(v.get("window_duration") or per)
            n = len(insts)
            singles = [dur[k] for k in ok if self.width[k] == 1]
            if n >= FEW and singles and min(singles) <= FILL_FRAC * W:
                kind = "filler"
            elif n >= FEW and any(self.clu[k] != "X" and self.home_ok(k) and dur[k] <= W + 1e-9 for k in ok):
                kind = "fast"
            else:
                # few instances, or a periodic network that needs a whole cluster (or more) to fit its window: its
                # instances are blocks on the timeline (rule R1)
                kind = "long"
            self.nets[net] = {"insts": dict(insts), "ng": len(ops), "dur": dur, "period": per, "W": W, "n": n,
                              "kind": kind, "margin": self.margin_of(net)}
        self.preds = collections.defaultdict(list)       # to -> [(from, lag)]
        for e in P.edges:
            self.preds[e["to"]].append((e["from"], int(e.get("lag", 0) or 0)))
        # a periodic network chained by a same-frame (lag 0) edge to another non-filler network is placed as timeline
        # blocks too, so producer and consumer are ordered inside each frame (rule R6)
        for to, prs in self.preds.items():
            for fr, lag in prs:
                if lag == 0 and to in self.nets and fr in self.nets and "filler" not in (self.nets[to]["kind"],
                                                                                       self.nets[fr]["kind"]):
                    self.nets[to]["kind"] = self.nets[fr]["kind"] = "long"
        self.fast = [n for n, d in self.nets.items() if d["kind"] == "fast"]
        self.fill = [n for n, d in self.nets.items() if d["kind"] == "filler"]
        self.long = [n for n, d in self.nets.items() if d["kind"] == "long"]

    def home_ok(self, k):
        """a fast network's home: narrower than its cluster (K1: up to 3 of 4 harts), or a whole cluster when clusters
        are single machines (FireSim hetero: Gemmini hart | Saturn hart)"""
        return self.clu[k] != "X" and (self.width[k] < len(self.clusters[self.clu[k]]) or self.csize == 1)

    def margin_of(self, net):
        """the checker's end margin for this network (pair_factors.check: the student needs stu_margin before its
        window end); 0 without a factor table"""
        if self.table and net.startswith("sup"):          # k1-optab t9: support planned early, see pair_factors.check
            return float(os.environ.get("XPURT_PAIR_SUP_MARGIN_MS", "0"))
        return self.stu_margin if (self.table and net.startswith("stu")) else 0.0

    def release(self, net, k):
        return self.P.release(self.nets[net]["insts"][k])

    def deadline(self, net, k):
        return self.P.deadline(self.nets[net]["insts"][k])

    def factor(self, net, same, other):
        if not self.table:
            return 1.0
        import pair_factors
        return pair_factors.factor(self.table, net, set(same), set(other))

    def tname(self, k):
        return self.P.teams[k]


# ------------------------------------------------------------------------------------------------ bounds
def bounds(M):
    """sound reasons a ladder step cannot be met by any table (not structure-specific): -> list of strings"""
    out = []
    # (1) frame-edge chain inside one window: producer (lag 0) then consumer, each on its fastest team
    for to, prs in M.preds.items():
        for fr, lag in prs:
            if lag != 0 or to not in M.nets or fr not in M.nets:
                continue
            a, b = M.nets[fr], M.nets[to]
            if b["period"] != a["period"]:
                continue
            need = min(a["dur"].values()) + min(b["dur"].values())
            if need > b["W"] + 1e-6:
                out.append(f"chain {fr}->{to}: fastest {need:.1f} ms > window {b['W']:g} ms")
    # (2) window-aware hart time: every job on its cheapest-hart-time team whose duration fits its window
    tot = 0.0
    for net, d in M.nets.items():
        fits = [d["dur"][k] * M.width[k] for k in d["dur"] if d["dur"][k] <= d["W"] - d["margin"] + 1e-9]
        if not fits:
            out.append(f"{net}: no team fits its window ({min(d['dur'].values()):.1f} > {d['W']:g} ms)")
            continue
        tot += d["n"] * min(fits)
    if tot > M.NH * M.capH + 1e-6:
        out.append(f"window-aware hart time {tot:.0f} ms > {M.NH} x cap x H = {M.NH * M.capH:.0f} ms")
    return out


# ------------------------------------------------------------------------------------------------ timeline
class Timeline:
    """per-hart busy intervals of long jobs and migrated fast instances (fast home teams are reserved separately)"""

    def __init__(self, H, NH=8):
        self.H, self.NH = H, NH
        self.busy = {h: [] for h in range(NH)}         # sorted (s, e, tag)

    def copy(self):
        t = Timeline(self.H, self.NH)
        t.busy = {h: list(v) for h, v in self.busy.items()}
        return t

    def free(self, harts, s, e, ignore=()):
        for h in harts:
            for a, b, tg in self.busy[h]:
                if tg in ignore:
                    continue
                if a < e - 1e-9 and b > s + 1e-9:
                    return False
        return True

    def add(self, harts, s, e, tag):
        for h in harts:
            self.busy[h].append((s, e, tag))
            self.busy[h].sort()

    def earliest(self, harts, s0, d, hi, ignore=()):
        """earliest start >= s0 with harts free for d, ending by hi; None if none"""
        cands = sorted({s0} | {b for h in harts for _, b, tg in self.busy[h] if b > s0 and tg not in ignore})
        for s in cands:
            if s + d > hi + 1e-9:
                return None
            if self.free(harts, s, s + d, ignore):
                return s
        return None


# ------------------------------------------------------------------------------------------------ search
class Search:
    """depth-first enumeration of fast placements x long-job teams on the block timeline"""

    def __init__(self, M, max_nodes=300000, max_leaves=4000):
        self.M = M
        self.max_nodes, self.max_leaves = max_nodes, max_leaves
        self.nodes, self.leaves = 0, []
        self.slack = float(_env("XPURT_HEUR_SLACK", "0.01"))
        self.jobs = self._long_order()

    # ---- options
    def fast_home_options(self, net):
        M, d = self.M, self.M.nets[net]
        out = []
        for k, du in d["dur"].items():
            if M.clu[k] == "X" or not M.home_ok(k):
                continue
            if du * M.nets[net].get("f_alone", 1.0) > d["W"] - d["margin"] + 1e-9:
                continue
            out.append(k)
        if not out:
            return []
        wmin = min(M.width[k] for k in out)
        # the narrowest width that fits (rule R2); its sibling teams are the alternatives
        return sorted([k for k in out if M.width[k] == wmin], key=lambda k: (d["dur"][k], M.tname(k)))

    def migrate_options(self, net, home):
        """None (no migration), one team on the other cluster, or a rotation over the two other-cluster teams"""
        M, d = self.M, self.M.nets[net]
        other = [k for k in d["dur"] if M.clu[k] not in ("X", M.clu[home]) and M.width[k] == M.width[home]
                 and d["dur"][k] <= d["W"] - d["margin"] + 1e-9]
        other.sort(key=lambda k: (d["dur"][k], M.tname(k)))
        opts = [None] + [(k,) for k in other]
        if len(other) >= 2:
            opts.append(tuple(other[:2]))
        return opts

    def long_options(self, net):
        M, d = self.M, self.M.nets[net]
        out = [k for k, du in d["dur"].items() if M.clu[k] != "X" and du <= d["W"] + 1e-9]     # at most one cluster
        # cheapest hart time first (narrow dedicated runs, rule R1), then speed
        return sorted(out, key=lambda k: (d["dur"][k] * M.width[k], d["dur"][k], M.tname(k)))

    def _long_order(self):
        """long job instances in list order: release, frame-edge depth (producers first), longer first"""
        M = self.M
        depth = {}

        def dep(n, seen=()):
            if n in depth:
                return depth[n]
            v = 0
            for fr, lag in M.preds.get(n, []):
                if fr in M.nets and fr not in seen and M.nets[fr]["kind"] == "long":
                    v = max(v, dep(fr, seen + (n,)) + 1)
            depth[n] = v
            return v
        J = []
        for n in M.long:
            for k in sorted(M.nets[n]["insts"]):
                J.append((M.release(n, k), dep(n), -min(M.nets[n]["dur"].values()), n, k))
        J.sort()
        return [(n, k) for *_, n, k in J]

    # ---- driver
    def run(self):
        M = self.M
        fast_opts = []
        for f in M.fast:
            homes = self.fast_home_options(f)
            if not homes:
                return []
            fast_opts.append([(h, mg) for h in homes for mg in self.migrate_options(f, h)])
        # fast homes must be disjoint, and a fast network's migration teams stay off every other fast home (rule R3).
        # Enumerated by backtracking in itertools.product order (same order as the full product, so the same
        # structures), checked incrementally and capped at XPURT_HEUR_COMBOS combinations: the full product is
        # (homes x migrations)^n_fast and does not fit in memory with many fast networks (hw-suite K3 P3, 8 det nets)
        cap = int(_env("XPURT_HEUR_COMBOS", "2000"))
        good = []

        def bt(i, cb, used):
            if len(good) >= cap:
                return
            if i == len(fast_opts):
                good.append(tuple(cb))
                return
            for (h, mg) in fast_opts[i]:
                hh = M.harts[h]
                if used & hh:
                    continue
                if any(M.harts[t2] & hh for (_, mg0) in cb for t2 in (mg0 or ())):
                    continue
                if any(M.harts[t2] & M.harts[h0] for (h0, _) in cb for t2 in (mg or ())):
                    continue
                cb.append((h, mg))
                bt(i + 1, cb, used | hh)
                cb.pop()
                if len(good) >= cap:
                    return
        bt(0, [], frozenset())
        self.n_combos = len(good)
        per = max(1, self.max_leaves // max(1, len(good)))
        for cb in good:
            if self.nodes >= self.max_nodes:
                break
            fast = {f: {"home": h, "mig": mg} for f, (h, mg) in zip(M.fast, cb)}
            before = len(self.leaves)
            self._dfs(0, fast, Timeline(M.H, M.NH), {}, {}, per + before)
        return self.leaves

    def _place_block(self, tl, fast, hit, harts, mig_h, s0, du, hi):
        """earliest start of a long block on `harts` (rule R4 two-phase frames): the fast networks in `hit` leave their
        home team for the block, i.e. every instance whose execution at its release would overlap the block moves to
        its migration team(s), which must be free from the first moved release to the last moved window end; an
        instance already running at a candidate start is waited for (the block starts when it ends).
        -> (s, e, {f: (a, b, moved instances)}) or None"""
        M = self.M
        ign = {f"~{f}" for f in hit}
        cand = {s0} | {b for h in harts | mig_h for _, b, tg in tl.busy[h] if b > s0 and tg not in ign}
        for f in hit:
            d = M.nets[f]
            dh = d["dur"][fast[f]["home"]]
            for k in d["insts"]:
                r = M.release(f, k)
                if r + dh > s0:
                    cand.add(r + dh + 0.05)
        for s in sorted(cand):
            e = s + du
            if e > hi + 1e-9:
                return None
            if not tl.free(harts, s, e, ign):
                continue
            moved, ok = {}, True
            for f in hit:
                d = M.nets[f]
                dh = d["dur"][fast[f]["home"]]
                ks = []
                for k in sorted(d["insts"]):
                    r = M.release(f, k)
                    if r < e - 1e-9 and r + dh > s + 1e-9:
                        if r < s - 1e-9:            # running at s: wait for it (a later candidate start)
                            ok = False
                            break
                        ks.append(k)
                if not ok:
                    break
                if ks:
                    a_ = M.release(f, ks[0])
                    b_ = min(M.H, M.release(f, ks[-1]) + d["W"])
                    if not tl.free(mig_h, a_, b_, ign):
                        ok = False
                        break
                    moved[f] = (a_, b_, ks)
            if ok:
                return s, e, moved
        return None

    def _dfs(self, i, fast, tl, place, disp, stop_at):
        M = self.M
        if len(self.leaves) >= stop_at or self.nodes >= self.max_nodes:
            return
        self.nodes += 1
        if i == len(self.jobs):
            leaf = finish(M, fast, tl, place, disp)
            if leaf is not None:
                self.leaves.append(leaf)
            return
        net, k = self.jobs[i]
        d = M.nets[net]
        rel, dl = M.release(net, k), M.deadline(net, k)
        s0 = rel
        for fr, lag in M.preds.get(net, []):
            if fr in M.nets and M.nets[fr]["kind"] == "long" and k - lag >= 0 and (fr, k - lag) in place:
                s0 = max(s0, place[(fr, k - lag)][2])
        opts = self.long_options(net)
        prev = [place[(net, kk)][0] for kk in range(k - 1, -1, -1) if (net, kk) in place][:1]
        if prev:                                    # rule R5: an instance first tries its network's previous team
            opts = prev + [T for T in opts if T != prev[0]]
        for T in opts:
            du = d["dur"][T]
            harts = M.harts[T]
            hi = dl - self.slack * d["W"]
            # fast networks whose home team this block takes must migrate for the job's span
            hit = [f for f, F in fast.items() if harts & M.harts[F["home"]]]
            if any(fast[f]["mig"] is None for f in hit):
                continue
            mig_h = set()
            for f in hit:
                for t2 in fast[f]["mig"]:
                    mig_h |= M.harts[t2]
            if mig_h & harts:
                continue
            pl = self._place_block(tl, fast, hit, harts, mig_h, s0, du, hi)
            if pl is None:
                continue
            s, e, moved = pl
            # loads: long work on every hart under the cap (fast and filler work is checked at the leaf)
            tl2 = tl.copy()
            tl2.add(harts, s, e, f"{net}{k}")
            disp2 = dict(disp)
            for f, (a_, b_, ks) in moved.items():
                disp2[f] = disp2.get(f, []) + [(a_, b_, tuple(ks))]
                for t2 in fast[f]["mig"]:
                    tl2.add(M.harts[t2], a_, b_, f"~{f}")
            if any(sum(b_ - a_ for a_, b_, tg in tl2.busy[h] if not tg.startswith("~")) > M.capH + 1e-6
                   for h in harts):
                continue
            place2 = dict(place)
            place2[(net, k)] = (T, s, e)
            self._dfs(i + 1, fast, tl2, place2, disp2, stop_at)


# ------------------------------------------------------------------------------------------------ leaf
def _fast_instances(M, f, F, disp):
    """instance -> team list (fixed team or rotation entry) for fast network f"""
    d = M.nets[f]
    out = {}
    rot = 0
    for k in sorted(d["insts"]):
        moved = any(k in ks for _, _, ks in disp.get(f, []))
        if moved:
            mg = F["mig"]
            out[k] = mg[rot % len(mg)]
            rot += 1
        else:
            out[k] = F["home"]
    return out


def _overlap(a, b, c, d):
    return max(0.0, min(b, d) - max(a, c))


def finish(M, fast, tl, place, disp):
    """complete a long-job placement: fast instances (home / migrated / overflow), loads, co-run factors, fillers.
    -> leaf dict or None when the cap or a window cannot hold"""
    H, capH = M.H, M.capH
    load = collections.Counter()
    for (net, k), (T, s, e) in place.items():
        for h in M.harts[T]:
            load[h] += e - s
    finst = {}
    for f, F in fast.items():
        inst = _fast_instances(M, f, F, disp)
        d = M.nets[f]
        for k, T in inst.items():
            for h in M.harts[T]:
                load[h] += d["dur"][T]
        finst[f] = inst
    # overflow: a fast home over the cap moves its last instances to the least-loaded same-width team whose harts are
    # free of long jobs in those instances' windows (rule R2 / hand move 5)
    over = {}
    # a fast home over the cap moves its last instances to another team (rule R2 / hand move 5): same width first, then
    # wider; another fast network's home is allowed when its load has room (the agent put the MPC tail on the student's
    # pair and the student's tail on 0123 after the long jobs). Passes repeat until no home is over the cap.
    for _pass in range(3):
        moved_any = False
        for f, F in fast.items():
            d = M.nets[f]
            home = F["home"]
            ex = max(load[h] for h in M.harts[home]) - capH
            if ex <= 1e-6:
                continue
            need = int(np.ceil(ex / d["dur"][home])) + 1
            alts = [k for k in d["dur"] if M.width[k] >= M.width[home] and M.clu[k] != "X"
                    and not (M.harts[k] & M.harts[home]) and d["dur"][k] <= d["W"] - d["margin"] + 1e-9]
            best = None
            for T in sorted(alts, key=lambda k: (M.width[k], any(M.harts[k] & M.harts[G["home"]] for g, G in fast.items()
                                                                  if g != f),
                                                 max(load[h] for h in M.harts[k]), M.tname(k))):
                ks = []
                for k in sorted(finst[f], reverse=True):
                    if finst[f][k] != home:
                        continue
                    r = M.release(f, k)
                    if tl.free(M.harts[T], r, r + d["W"]):
                        ks.append(k)
                    if len(ks) >= need:
                        break
                if len(ks) < need or not all(load[h] + need * d["dur"][T] <= capH for h in M.harts[T]):
                    continue
                # instances of other fast networks on T whose windows overlap the moved ones move out of the way
                # (cascade): to the narrowest free team of at least their width outside T and f's home
                casc, ok = [], True
                for g, G in fast.items():
                    if g == f or not (M.harts[finst[g][next(iter(finst[g]))]] | M.harts[G["home"]]) & M.harts[T]:
                        continue
                    dg = M.nets[g]
                    for k2, T2 in finst[g].items():
                        if not (M.harts[T2] & M.harts[T]):
                            continue
                        r2 = M.release(g, k2)
                        if not any(_overlap(r2, r2 + dg["W"], M.release(f, k), M.release(f, k) + d["W"]) > 0 for k in ks):
                            continue
                        alt = [x for x in dg["dur"] if M.width[x] >= M.width[T2] and M.clu[x] != "X"
                               and not (M.harts[x] & (M.harts[T] | M.harts[home]))
                               and dg["dur"][x] <= dg["W"] - dg["margin"] + 1e-9 and tl.free(M.harts[x], r2, r2 + dg["W"])
                               and not any(M.harts[x] & M.harts[H_["home"]] for h_, H_ in fast.items())
                               and all(load[h] + dg["dur"][x] <= capH for h in M.harts[x])]
                        if not alt:
                            ok = False
                            break
                        x = min(alt, key=lambda x: (M.width[x], M.tname(x)))
                        casc.append((g, k2, T2, x))
                    if not ok:
                        break
                if ok:
                    best = (T, ks)
                    break
            if best is None:
                REJ["overflow"] += 1
                return None
            T, ks = best
            for g, k2, T2, x in casc:
                finst[g][k2] = x
                dg = M.nets[g]
                for h in M.harts[T2]:
                    load[h] -= dg["dur"][T2]
                for h in M.harts[x]:
                    load[h] += dg["dur"][x]
                over[g] = (over[g][0], over[g][1] + [k2]) if g in over else (x, [k2])
            for k in ks:
                finst[f][k] = T
                for h in M.harts[home]:
                    load[h] -= d["dur"][home]
                for h in M.harts[T]:
                    load[h] += d["dur"][T]
            over[f] = (over[f][0], over[f][1] + ks) if f in over else (T, ks)
            moved_any = True
        if not moved_any:
            break
    if any(load[h] > capH + 1e-6 for h in range(M.NH)):
        REJ["cap"] += 1
        return None
    # co-run factors (only with a table): fast instances at release, long jobs at their block
    worst = {}
    fwin = {}
    if M.table:
        spans = []          # (net, s, e, harts)
        for (net, k), (T, s, e) in place.items():
            spans.append((net, s, e, M.harts[T]))
        for f, inst in finst.items():
            d = M.nets[f]
            for k, T in inst.items():
                r = M.release(f, k)
                spans.append((f, r, r + d["dur"][T], M.harts[T]))

        def corun(net, s, e, harts):
            cl = set(M.clusters[M.cl_of[min(harts)]])
            same, other = set(), set()
            for n2, a, b, h2 in spans:
                if n2 == net or h2 & harts:
                    continue
                if _overlap(s, e, a, b) >= OVL * (e - s):
                    (same if (h2 & cl) else other).add(n2)
            return same, other

        for (net, k), (T, s, e) in place.items():
            fa = M.factor(net, *corun(net, s, e, M.harts[T]))
            if e + (e - s) * (fa - 1.0) > M.deadline(net, k) + 1e-6:
                REJ["long co-run"] += 1
                return None
            worst[(net, k)] = fa
        for f, inst in finst.items():
            d = M.nets[f]
            fmax = 0.0
            for k, T in inst.items():
                r = M.release(f, k)
                fa = M.factor(f, *corun(f, r, r + d["dur"][T], M.harts[T]))
                if d["dur"][T] * fa + d["margin"] > d["W"] + 1e-6:
                    REJ[f"fast co-run {f}@{M.tname(T)}"] += 1
                    return None
                fmax = max(fmax, fa)
            fwin[f] = fmax
    # fillers (rule R7): per instance a short choice of single harts, allocated greedily in release order against
    # (1) free time in the instance's window (gaps of fast teams count), then (2) long blocks with slack (a block may
    # absorb fillers between its op groups up to its slack), always within the per-hart cap room
    fill = alloc_fillers(M, tl, place, finst, load)
    if fill is None:
        REJ["fillers"] += 1
        return None
    maxload = max(load[h] for h in range(M.NH)) / H
    incons = sum(1 for n in M.long if len({M.tname(T) for (n2, _), (T, _, _) in place.items() if n2 == n}) > 1)
    tot = sum(load.values())
    nmig = sum(len(v) for v in disp.values())
    return {"fast": fast, "finst": finst, "over": over, "place": place, "disp": disp, "fill": fill, "load": dict(load),
            "maxload": maxload, "hart_time": tot, "nmig": nmig, "incons": incons, "worst": worst, "fwin": fwin,
            "busy": {h: list(v) for h, v in tl.busy.items()}}


def alloc_fillers(M, tl, place, finst, load):
    """-> {net: {inst: [team, ...]}} or None (no room); `load` is updated with the primary picks"""
    capH = M.capH
    # slack of every long block: up to the next block on its harts (migration spans included), its deadline (less
    # the co-run inflation estimate) and the start of its lag-0 consumers
    slack, blk = {}, collections.defaultdict(list)
    for (net, k), (T, s, e) in place.items():
        hi = M.deadline(net, k)
        for h in M.harts[T]:
            for a, b, tg in tl.busy[h]:
                if tg != f"{net}{k}" and a >= e - 1e-9:
                    hi = min(hi, a)
        for to, prs in M.preds.items():
            for fr, lag in prs:
                if fr == net and lag == 0 and (to, k) in place:
                    hi = min(hi, place[(to, k)][1])
        slack[(net, k)] = max(0.0, hi - e)
        for h in M.harts[T]:
            blk[h].append((s, e, (net, k)))
    fastb = collections.defaultdict(list)
    for f, inst in finst.items():
        df = M.nets[f]
        for kk, TT in inst.items():
            rr = M.release(f, kk)
            for h in M.harts[TT]:
                fastb[h].append((rr, rr + df["dur"][TT]))
    used = collections.Counter()
    items = []
    for n in M.fill:
        d = M.nets[n]
        singles = sorted([k for k in d["dur"] if M.width[k] == 1], key=lambda k: M.tname(k))
        for k in sorted(d["insts"]):
            items.append((M.release(n, k), n, k, singles))
    items.sort(key=lambda x: (x[0], list(M.fill).index(x[1]), x[2]))
    fill = {n: {} for n in M.fill}
    for r, n, k, singles in items:
        d = M.nets[n]
        a, b = r, r + d["W"]
        cands = []
        for T in singles:
            h = next(iter(M.harts[T]))
            dd = d["dur"][T]
            if capH - load[h] < dd - 1e-9:
                continue
            busy = sum(_overlap(a, b, s_, e_) for s_, e_, tg in tl.busy[h] if not tg.startswith("~"))
            busy += sum(_overlap(a, b, s_, e_) for s_, e_ in fastb[h])
            free = (b - a) - busy - used[(h, a)]
            por = [(slack[j], j) for s_, e_, j in blk[h] if _overlap(a, b, s_, e_) > 0 and slack[j] >= dd]
            if free >= 1.2 * dd:
                cands.append((0, -free, -(capH - load[h]), M.tname(T), T, h, None))
            elif por:
                sl, j = max(por)
                cands.append((1, -sl, -(capH - load[h]), M.tname(T), T, h, j))
        if not cands:
            return None
        cands.sort()
        _, _, _, _, T, h, j = cands[0]
        dd = d["dur"][T]
        load[h] += dd
        used[(h, a)] += dd
        if j is not None:
            slack[j] -= dd
        # the choice list: the 3 best candidates; with XPURT_HEUR_FILL_FREE (opt-in, not in the K1 evaluation) only
        # harts with free time in the window when there are any (a hart inside a long block is a fallback only)
        free_c = [c for c in cands if c[0] == 0] if _env("XPURT_HEUR_FILL_FREE") else []
        fill[n][k] = [c[4] for c in (free_c or cands)[:3]]
    return fill


def rank_key(M, leaf):
    """agent-like first: fewest migrations (R3: dedicated teams), one team per network across instances, then the
    lowest planned peak load (in 0.02 steps), least hart time; then a stable name order"""
    sig = json.dumps({f"{n}{k}": M.tname(T) for (n, k), (T, _, _) in sorted(leaf["place"].items())}, sort_keys=True)
    # the table as run: per fast network its home and the teams its instances actually use (an unused migration
    # option is the same table)
    sig += json.dumps({f: (M.tname(F["home"]), sorted({M.tname(T) for T in leaf["finst"][f].values()}))
                       for f, F in leaf["fast"].items()})
    sig += json.dumps({n: sorted({tuple(M.tname(T) for T in v) for v in ch.values()}) for n, ch in leaf["fill"].items()})
    # co-run exposure (rule R9, cluster separation): measured factor excess of the fast network and the long jobs
    risk = sum(max(0.0, v - 1.0) for v in leaf["fwin"].values()) + sum(max(0.0, v - 1.0) for v in leaf["worst"].values())
    return (leaf["nmig"], leaf["incons"], round(risk / 0.02), round(leaf["maxload"] / 0.02), round(leaf["hart_time"], 0),
            sig)


def shape_key(M, leaf):
    """the structure with every team replaced by (cluster, width, cost of each network on it): equal keys are
    symmetric twins"""
    def tk(net, T):
        return (M.clu[T], M.width[T], round(M.nets[net]["dur"][T], 1))
    a = sorted((n, k, tk(n, T)) for (n, k), (T, _, _) in leaf["place"].items())
    b = sorted((f, tk(f, F["home"]), tuple(sorted({tk(f, T) for T in leaf["finst"][f].values()})))
               for f, F in leaf["fast"].items())
    return json.dumps([a, b], default=str)


# ------------------------------------------------------------------------------------------------ proposal
def _ranges(ks):
    """sorted ints -> selector list of 'a-b' strings"""
    out = []
    ks = sorted(ks)
    i = 0
    while i < len(ks):
        j = i
        while j + 1 < len(ks) and ks[j + 1] == ks[j] + 1:
            j += 1
        out.append(f"{ks[i]}-{ks[j]}" if j > i else ks[i])
        i = j + 1
    return out


def to_proposal(M, leaf):
    """the leaf as an agent-schema proposal (validated and subsolved by agent_solver)"""
    A_ = []
    for f, inst in leaf["finst"].items():
        d = M.nets[f]
        byT = collections.defaultdict(list)
        for k, T in inst.items():
            byT[T].append(k)
        fa = leaf["fwin"].get(f, 1.0)
        for T, ks in sorted(byT.items(), key=lambda x: (-len(x[1]), M.tname(x[0]))):
            hi = d["W"] - d["margin"] - max(0.0, fa - 1.0) * d["dur"][T]
            hi = max(hi, d["dur"][T] + 0.5)
            r = {"net": f, "inst": _ranges(ks), "team": M.tname(T)}
            if M.table or hi < d["W"] - 1e-9:
                r["rel_window"] = [0, round(hi, 3)]
            A_.append(r)
    for (net, k), (T, s, e) in sorted(leaf["place"].items(), key=lambda x: (x[0][0], x[0][1])):
        d = M.nets[net]
        # the block's slot on its team: from the end of the previous block on any of its harts to the start of the
        # next one (or the window end), minus the co-run inflation (rule R4 windows)
        lo, hi = M.release(net, k), M.deadline(net, k)
        for h in M.harts[T]:
            for a, b, tg in leaf["busy"][h]:
                if tg == f"{net}{k}":
                    continue
                if b <= s + 1e-9:
                    lo = max(lo, b)
                elif a >= e - 1e-9:
                    hi = min(hi, a)
        for f, F in leaf["fast"].items():          # a block that moved a fast network stays inside that span
            if M.harts[T] & M.harts[F["home"]]:
                Pf = M.nets[f]["period"]
                for a, b, ks in leaf["disp"].get(f, []):
                    if s - 1e-9 <= a <= s + Pf + 1e-9:
                        # the block keeps its place between the last home instance before it and the first one after
                        lo = max(lo, s - 0.05)
                        if ks[-1] + 1 in M.nets[f]["insts"]:
                            hi = min(hi, M.release(f, ks[-1] + 1))
        fa = leaf["worst"].get((net, k), 1.0)
        hi = min(hi, M.deadline(net, k) - max(0.0, fa - 1.0) * (e - s))
        A_.append({"net": net, "inst": k, "team": M.tname(T), "window": [round(lo, 3), round(hi, 3)]})
    for n, ch in leaf["fill"].items():
        grp = collections.defaultdict(list)
        for k, pick in ch.items():
            grp[tuple(pick)].append(k)
        for pick, ks in sorted(grp.items(), key=lambda x: min(x[1])):
            A_.append({"net": n, "inst": _ranges(ks), "choice": [M.tname(T) for T in pick]})
    note = "; ".join(f"{n}{k}@{M.tname(T)} {s:.0f}-{e:.0f}" for (n, k), (T, s, e) in sorted(leaf["place"].items()))
    note += " | " + "; ".join(f"{f}@{M.tname(F['home'])}" + (f"->{'/'.join(M.tname(x) for x in F['mig'])}" if F["mig"] else "")
                              for f, F in leaf["fast"].items())
    return {"notes": note, "assign": A_}


# ------------------------------------------------------------------------------------------------ subsolve (det.)
_BASE = {}


def settings(det=None):
    """the subsolve setting list: XPURT_HEUR_PORTFOLIO (JSON list of {"det", "subw", "interleave", "satp"}; a structure
    passes when any setting's table passes, the first passing setting in list order is kept) or the single setting of
    XPURT_HEUR_DET / _SUBW / _INTERLEAVE / _SATP"""
    pf = _env("XPURT_HEUR_PORTFOLIO")
    if pf:
        return json.loads(pf)
    if not any(_env(k) for k in ("XPURT_HEUR_DET", "XPURT_HEUR_SUBW", "XPURT_HEUR_INTERLEAVE", "XPURT_HEUR_SATP")):
        return [dict(x) for x in DEFAULT_PORTFOLIO]
    return [{"det": float(det if det is not None else _env("XPURT_HEUR_DET", "5")),
             "subw": int(_env("XPURT_HEUR_SUBW", "1")), "interleave": bool(_env("XPURT_HEUR_INTERLEAVE")),
             "satp": json.loads(_env("XPURT_HEUR_SATP")) if _env("XPURT_HEUR_SATP") else None}]


def _payload(P, allowed, window, st):
    from cpsat_scheduler import build_payload
    key = id(P)
    if key not in _BASE:
        m = build_payload(P.ctx, time_limit=60.0, restrict_to_nonperiodic=getattr(P, "restrict_to_nonperiodic", True),
                          workers=1)
        _BASE.clear()
        _BASE[key] = m
    m = dict(_BASE[key])
    det = float(st.get("det", 5))
    m.update(allowed=allowed, window=window, H=int(round(P.H * SCALE)),
             job_last=[J["ops"][-1] for J in P.jobs.values()],
             cap_us=int(P.cap * P.H * SCALE) if any(len(a) > 1 for a in allowed) else None,
             workers=int(st.get("subw", 1)), random_seed=0, det_time=det, time_limit=det * 6 + 30)
    if st.get("interleave"):
        # deterministic multi-subsolver search: `subw` subsolvers interleaved in fixed batches (CP-SAT
        # interleave_search; it uses up to `subw` threads, the result does not depend on their timing)
        m["interleave"] = True
    if st.get("satp"):
        m["sat_params"] = st["satp"]
    return m


def list_time(P, allowed, window):
    """deterministic ASAP timing of a fixed structure (the subsolve setting {"list": true}): ops in topological order,
    jobs by release, each op at its earliest start (release / window start, predecessors' ends plus transfer) where every
    machine of its team is free (gap insertion); a choice op takes the team with the earliest end. Windows' ends are not
    enforced (the checker scores lateness). For very large specs, where the CP-SAT subsolve cannot even build a first
    table (FireSim bimodal, 74,747 ops). -> (t ms, combo)"""
    import bisect
    import heapq
    c = P.ctx
    n = c.n
    rel = np.array(c.min_start, dtype=float)
    lo = np.array([(window[i][0] / SCALE if window[i] and window[i][0] is not None else 0.0) for i in range(n)])
    est0 = np.maximum(rel, lo)
    job_rel = {jn: P.release(jn) for jn in P.jobs}
    key = [(job_rel[P.op_job[i]], i) for i in range(n)]
    indeg = [len(c.pred[i]) for i in range(n)]
    heap = [key[i] for i in range(n) if indeg[i] == 0]
    heapq.heapify(heap)
    starts = {m: [] for m in range(len(c.machines))}      # per machine sorted starts / ends of busy intervals
    ends = {m: [] for m in range(len(c.machines))}
    cm = [[c.machines.index(x) for x in cb] for cb in c.combos]
    t = np.zeros(n)
    combo = [0] * n
    fin = np.zeros(n)

    def earliest(ms, s, d):
        while True:
            moved = False
            for m in ms:
                S_, E_ = starts[m], ends[m]
                j = bisect.bisect_right(S_, s) - 1          # last interval starting at or before s
                if j >= 0 and E_[j] > s + 1e-12:
                    s = E_[j]
                    moved = True
                j = bisect.bisect_left(S_, s)
                if j < len(S_) and S_[j] < s + d - 1e-12 and E_[j] > s + 1e-12:   # next interval starts before s + d
                    s = E_[j]
                    moved = True
            if not moved:
                return s

    while heap:
        _, i = heapq.heappop(heap)
        best = None
        for k in allowed[i]:
            d = float(c.dur[i, k])
            s = est0[i]
            for p_ in c.pred[i]:
                s = max(s, fin[p_] + float(c.transfer[c.first_machine[combo[p_]]][c.first_machine[k]]))
            s = earliest(cm[k], s, d)
            if best is None or s + d < best[0] + best[1] - 1e-12:
                best = (s, d, k)
        s, d, k = best
        t[i], combo[i], fin[i] = s, k, s + d
        if d > 1e-12:                                    # zero-length ops occupy nothing
            for m in cm[k]:
                j = bisect.bisect_right(starts[m], s)
                starts[m].insert(j, s)
                ends[m].insert(j, s + d)
        for q in c.succ[i]:
            indeg[q] -= 1
            if indeg[q] == 0:
                heapq.heappush(heap, key[q])
    return t, combo


def _run_sub(args):
    py, path_in, path_out = args
    t0 = time.time()
    pr = subprocess.run([py, A._SUBSOLVE, path_in, path_out], capture_output=True, text=True)
    return pr.returncode, time.time() - t0


def evaluate(P, props, det, batch, stop_on_ok=True, log=None):
    """subsolve + check a list of proposals in fixed-order batches, each proposal under every subsolve setting of
    settings(); -> list of result dicts (in proposal order; per proposal the first passing setting, else the lowest
    score). `batch` = subsolves run at once."""
    from cpsat_scheduler import cpsat_available
    py = cpsat_available()
    S = settings(det)
    if P.ctx.n > int(_env("XPURT_HEUR_LIST_OPS", "20000")) and not _env("XPURT_HEUR_PORTFOLIO"):
        # very large specs: the CP-SAT subsolve does not reach a first table (74,747 ops); list timing only
        S = [{"list": True}]
    per = max(1, batch // len(S))
    res = []
    with tempfile.TemporaryDirectory() as td:
        for b0 in range(0, len(props), per):
            chunk = props[b0:b0 + per]
            jobs = []
            for j, prop in enumerate(chunk):
                allowed, window, errs, warns = A.validate(P, prop)
                r = {"idx": b0 + j, "prop": prop, "errs": errs, "warns": warns, "subs": []}
                res.append(r)
                if errs:
                    if log:
                        log(f"  heur cand {b0 + j}: invalid ({'; '.join(errs)[:200]})")
                    continue
                for si, st in enumerate(S):
                    if st.get("list"):
                        t0 = time.time()
                        tl_, cb_ = list_time(P, allowed, window)
                        chk = A.check(P, tl_, cb_)
                        r["subs"].append({"setting": si, "wall": round(time.time() - t0, 2), "status": "LIST", "t": tl_,
                                          "combo": list(cb_), "chk": chk, "score": chk["score"], "ok": chk["ok"]})
                        if log:
                            log(f"  heur cand {r['idx']}/s{si}: LIST {time.time() - t0:.1f}s score={chk['score']:.1f} "
                                f"max_util={chk['max_util']:.3f} ok={chk['ok']}")
                        continue
                    a, o = os.path.join(td, f"m{b0 + j}_{si}.json"), os.path.join(td, f"s{b0 + j}_{si}.json")
                    json.dump(_payload(P, allowed, window, st), open(a, "w"))
                    jobs.append((r, si, (py, a, o)))
            with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, batch)) as ex:
                outs = list(ex.map(_run_sub, [x for _, _, x in jobs]))
            for (r, si, (_, a, o)), (rc, wall) in zip(jobs, outs):
                q = {"setting": si, "wall": round(wall, 2)}
                r["subs"].append(q)
                if rc != 0 or not os.path.exists(o):
                    q["err"] = f"subsolve rc={rc}"
                    if log:
                        log(f"  heur cand {r['idx']}/s{si}: subsolve failed rc={rc}")
                    continue
                sub = json.load(open(o))
                q["status"] = sub["status"]
                if sub.get("start") is None:
                    if log:
                        log(f"  heur cand {r['idx']}/s{si}: {sub['status']} {wall:.1f}s (no schedule)")
                    continue
                t = np.asarray(sub["start"], dtype=float) / SCALE
                chk = A.check(P, t, sub["combo"])
                q.update(t=t, combo=list(sub["combo"]), chk=chk, score=chk["score"], ok=chk["ok"])
                if log:
                    log(f"  heur cand {r['idx']}/s{si}: {sub['status']} {wall:.1f}s score={chk['score']:.1f} "
                        f"max_util={chk['max_util']:.3f} ok={chk['ok']}"
                        + (f" pair_late={chk['pair']['n_late']}" if 'pair' in chk else ""))
            for r in res[len(res) - len(chunk):]:
                got = [q for q in r["subs"] if q.get("chk")]
                r["sub_wall"] = round(sum(q["wall"] for q in r["subs"]), 2)
                r["sub_status"] = "/".join(str(q.get("status")) for q in r["subs"])
                if not got:
                    if not r["errs"] and r["subs"] and all(q.get("err") for q in r["subs"]):
                        r["errs"] = [r["subs"][0]["err"]]
                    continue
                q = next((q for q in got if q["ok"]), None) or min(got, key=lambda q: (q["score"], q["setting"]))
                r.update(t=q["t"], combo=q["combo"], chk=q["chk"], score=q["score"], ok=q["ok"], setting=q["setting"])
                for q in r["subs"]:
                    for k in ("t", "combo", "chk"):
                        q.pop(k, None)
            if stop_on_ok and any(r.get("ok") for r in res):
                break
    return res


def repair(P, r, pad=0.5):
    """the proposal of evaluated result r with one extra window rule per co-run-late job: the job must end by its
    subsolved end minus its replay overrun (and pad ms)"""
    prop = json.loads(json.dumps(r["prop"]))
    t, combo = np.asarray(r["t"], dtype=float), r["combo"]
    c = P.ctx
    for jn, over, _fa, _pairs in r["chk"]["pair"]["late"]:
        if jn not in P.jobs or over <= 0:
            continue
        J = P.jobs[jn]
        last = J["ops"][-1]
        e = float(t[last] + c.dur[last, int(combo[last])])
        hi = e - float(over) - pad
        rel = P.release(jn)
        if hi <= rel:
            continue
        prop["assign"].append({"net": J["net"], "inst": int(J["inst"]), "window": [round(rel, 3), round(hi, 3)]})
    prop["notes"] = prop.get("notes", "") + f" | repair of cand {r['idx']}"
    return prop


# ------------------------------------------------------------------------------------------------ the solver
def heur_solve(P, step_name=""):
    """-> dict(best=..., status, bounds, n_leaves, n_eval, wall) ; best = {'t','combo','chk','prop'} or None"""
    t0 = time.time()
    table = None
    if _env("XPURT_PAIR_FACTORS"):
        import pair_factors
        table = pair_factors.load()
    M = Model(P, table)
    rec = {"step": step_name, "roles": {n: d["kind"] for n, d in M.nets.items()}}
    bd = bounds(M)
    rec["bounds"] = bd
    if bd:
        rec.update(status="bound", wall=round(time.time() - t0, 2))
        print(f"  heur: {step_name}: bound: {'; '.join(bd)}", flush=True)
        return None, rec
    S = Search(M, max_nodes=int(_env("XPURT_HEUR_NODES", "300000")), max_leaves=int(_env("XPURT_HEUR_LEAVES", "4000")))
    leaves = S.run()
    leaves.sort(key=lambda L: rank_key(M, L))
    # distinct structures only (the timeline can reach one structure through several orders)
    seen, uniq = set(), []
    for L in leaves:
        k = rank_key(M, L)[5]
        if k not in seen:
            seen.add(k)
            uniq.append(L)
    # symmetric twins (the same structure up to swapping teams of equal cluster and width, e.g. 45 <-> 67, whose
    # costs are identical) go after every distinct shape, so the top K are diverse
    if _env("XPURT_HEUR_SYM", "1") != "0":
        shapes, first, twins = set(), [], []
        for L in uniq:
            sh = shape_key(M, L)
            (twins if sh in shapes else first).append(L)
            shapes.add(sh)
        uniq = first + twins
    rec.update(n_nodes=S.nodes, n_leaves=len(leaves), n_struct=len(uniq), search_s=round(time.time() - t0, 2))
    print(f"  heur: {step_name}: roles {rec['roles']}; {S.nodes} nodes, {len(uniq)} structures "
          f"in {rec['search_s']} s", flush=True)
    if not uniq:
        rec.update(status="no structure", wall=round(time.time() - t0, 2))
        return None, rec
    K = int(_env("XPURT_HEUR_K", "16"))
    props = [to_proposal(M, L) for L in uniq[:K]]
    res = evaluate(P, props, det=float(_env("XPURT_HEUR_DET", "5")), batch=int(_env("XPURT_HEUR_BATCH", "4")),
                   log=lambda s: print(s, flush=True))
    # repair (rule R10, the agent's feedback round): a structure whose subsolve met every deadline but whose co-run
    # replay ends some jobs late is re-timed with those jobs' windows tightened by their replay overrun
    R_ = int(_env("XPURT_HEUR_REPAIR", "4"))
    for rnd in range(int(_env("XPURT_HEUR_REPAIR_ROUNDS", "2"))):
        if R_ <= 0 or any(r.get("ok") for r in res):
            break
        cand = sorted([r for r in res if r.get("chk") and not r["chk"]["late"] and not r["chk"]["violations"]
                       and r["chk"].get("pair") and not r["chk"]["pair"]["ok"]],
                      key=lambda r: (r["score"], r["idx"]))[:R_]
        if not cand:
            break
        props2 = [repair(P, r) for r in cand]
        res2 = evaluate(P, props2, det=float(_env("XPURT_HEUR_DET", "5")), batch=int(_env("XPURT_HEUR_BATCH", "4")),
                        log=lambda s: print(s.replace("heur cand", f"heur repair{rnd + 1}"), flush=True), stop_on_ok=False)
        for j, r in enumerate(res2):
            r["idx"] = len(res) + j
            r["repair_of"] = cand[j]["idx"]
        res += res2
    rec["n_eval"] = len(res)
    rec["evals"] = [{"idx": r["idx"], "status": r.get("sub_status"), "ok": r.get("ok"), "score": r.get("score"),
                     "max_util": (r.get("chk") or {}).get("max_util"), "errs": r["errs"][:3],
                     "wall": r.get("sub_wall"), "setting": r.get("setting"), "subs": r.get("subs"), "notes": r["prop"]["notes"][:300]} for r in res]
    good = [r for r in res if r.get("ok")]
    scored = [r for r in res if r.get("chk")]
    best = None
    if good:
        best = good[0]
        rec["status"] = "feasible"
    elif scored:
        best = min(scored, key=lambda r: (r["score"], r["chk"]["max_util"], r["idx"]))
        rec["status"] = "best infeasible"
    else:
        rec["status"] = "no table"
    if best is not None:
        rec.update(best_idx=best["idx"], best_score=best["score"], max_util=best["chk"]["max_util"],
                   proposal=best["prop"])
    rec["wall"] = round(time.time() - t0, 2)
    return best, rec


def _log_rec(rec):
    d = _env("XPURT_HEUR_LOG")
    if not d:
        return
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "steps.jsonl"), "a") as f:
        f.write(json.dumps(rec, default=str) + "\n")


def make_solver(kind, spec, spec_path, cpsat_fn=None, fallback_fn=None, restrict_to_nonperiodic=True):
    """the `_greedy_fn(workload) -> (t, alpha)` of run_xpurt_schedule for `heur` / `heur+cpsat` (as agent_solver)"""
    def _fn(workload):
        name = os.path.splitext(os.path.basename(spec_path))[0]
        dd = _env("XPURT_HEUR_DUMP")
        if dd:
            os.makedirs(dd, exist_ok=True)
            with open(os.path.join(dd, name + ".pkl"), "wb") as f:
                pickle.dump({"workload": workload, "spec": spec}, f)
        P = A.Problem(workload, spec)
        P.restrict_to_nonperiodic = bool(restrict_to_nonperiodic)     # x's makespan definition for the subsolves
        print(f"  heur solver: {name}: {P.ctx.n} ops, {len(P.jobs)} jobs, {len(P.teams)} teams", flush=True)
        best, rec = heur_solve(P, name)
        _log_rec(rec)
        if best is not None and best["chk"]["ok"]:
            t, alpha = A.to_t_alpha(P, np.asarray(best["t"]) * SCALE, best["combo"])
            if kind == "heur+cpsat" and cpsat_fn is not None:
                ts = time.time()
                try:
                    t2, a2 = cpsat_fn(workload, warm_start=(t, alpha))
                    c2 = A.check(P, t2, list(np.argmax(a2, axis=1)))
                    print(f"  heur+cpsat: CP-SAT from the heur hint: ok={c2['ok']} max util {c2['max_util']:.3f} "
                          f"({time.time() - ts:.0f} s)", flush=True)
                    if c2["ok"]:
                        return t2, a2
                except Exception as e:
                    print(f"  heur+cpsat: CP-SAT from the hint failed ({e}); keeping the heur table", flush=True)
            return t, alpha
        if rec.get("status") == "bound":
            # a sound bound: no table at this step can pass; return the cheapest constructive table (rejected by the
            # util-cap ladder) without spending a CP-SAT solve
            from greedy_scheduler import greedy_schedule
            return greedy_schedule(workload)
        if kind == "heur+cpsat" and fallback_fn is not None and _env("XPURT_HEUR_FALLBACK", "cpsat") == "cpsat":
            print("  heur solver: no passing structure at this step; regular path", flush=True)
            return fallback_fn(workload)
        if best is not None:
            return A.to_t_alpha(P, np.asarray(best["t"]) * SCALE, best["combo"])
        from greedy_scheduler import greedy_schedule
        return greedy_schedule(workload)
    return _fn
