"""Agent solver target (opt-in: --solver agent | agent+cpsat; prototype 2026-12-04).

XPU-RT drives the loop; every LLM call is one short Claude Code session (claude_code_client.py, the ModelBlaster
client vendored). Per solver call (one fidelity-ladder step of schedule_with_util_cap):

  1. the step's workload is serialised: networks, periods / windows / instances, op groups per instance, frame edges,
     teams (hart sets) with per-team durations, walker hand-off costs, the per-hart cap, co-run factors if present;
  2. the agent returns a STRUCTURE PROPOSAL (fixed JSON schema, see `validate`): per network / instance / op-group
     range a team (fixed), a rotation over instances, or a short list the solver may choose from; optional time
     windows (phases); or give_up;
  3. XPU-RT validates it, runs the structure-fixed CP-SAT subsolve (_cpsat_subsolve.py: exact timings, soft deadlines
     so an infeasible structure still reports how late), the checker (overlap, windows, group order, frame edges,
     per-hart cap, planned misses), a naive time-triggered walker replay with a uniform overrun (informative) and,
     with XPURT_PAIR_FACTORS, k1-gran's measured pairwise co-run replay (pair_factors.check: part of feasibility);
  4. a compact result goes back in the next call: score, violations, per-hart busy time, a short Gantt summary.

The best checker-passing table is kept; the loop stops on a feasible table, the round cap, the $ budget, `give_up`, or
no improvement in K rounds. `agent` returns that table; `agent+cpsat` hands it to CP-SAT as a hint (the final solve can
only improve on it) and, at a step where the agent found nothing feasible, runs the regular CP-SAT path.

Configuration (environment; run_xpurt_schedule.py sets these from its --agent-* flags):
  XPURT_AGENT_PROMPT    prompt template (required; kept outside the repo). Placeholders: {problem} {history} {previous}
  XPURT_AGENT_RUNS      directory for transcripts, call log, cache, per-solve records (required; outside the repo)
  XPURT_AGENT_MODEL     Claude Code model alias (default opus)        XPURT_AGENT_EFFORT  --effort level (optional)
  XPURT_AGENT_MAX_USD   hard $ budget per solve (process; default 5)  XPURT_AGENT_ROUNDS  rounds per step (default 6)
  XPURT_AGENT_PATIENCE  stop a step after K rounds without improvement (default 2)
  XPURT_AGENT_STEP_USD  stop a step once its calls cost this much (default: no per-step cap)
  XPURT_AGENT_SUB_S     subsolve time limit in s (default 30)         XPURT_AGENT_SUB_WORKERS (default 4)
  XPURT_AGENT_CAP       per-hart cap (default: the spec's hardware.util_cap, else 0.91)
  XPURT_AGENT_NO_CACHE  1 = ignore cached responses   XPURT_AGENT_REP  replicate tag (independent run, own cache)
  XPURT_PAIR_FACTORS    k1-gran pairwise co-run factor table: its replay (pair_factors.check) becomes part of feasibility
  XPURT_AGENT_NAMING    k1 | generic | auto (default): machine / team names (generic: kind letter + core indices)
  XPURT_AGENT_KINDS     generic naming: kind -> letter, e.g. "CPU_P=X,CPU_E=A" (default P / E / H / G)
  XPURT_AGENT_CALL_LOG  per-call JSONL log (default <XPURT_AGENT_RUNS>/calls.jsonl)
  XPURT_SOLVE_LOCK      flock(2) path held around each CP-SAT subprocess (subsolve and final solve) only
  XPURT_AGENT_IMPROVE   1 = improvement loop (opt-in, solver_sweep 2026-12-04): a checker-feasible table does not end the step;
                        rounds continue while the outer-chain makespan A (max end of the one-shot jobs' ops; all ops when
                        none) improves; the step stops after XPURT_AGENT_ROUNDS rounds or XPURT_AGENT_PATIENCE rounds without a
                        feasible improvement of A (> 0.05 %). Every feedback states A, the best A so far and the objective.
  XPURT_AGENT_SEED_TABLE  (improvement loop) an XPU-RT schedule (dispatches) of the same spec, e.g. CP-SAT warm-best's final
                        table: shown to the agent as a REFERENCE (its A, checker result and Gantt), context only; it is never
                        returned as the agent's table.
Reproducibility: responses are cached per (problem hash, model, prompt hash) and round; a rerun replays them.
"""
from __future__ import annotations

import collections
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import time

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_SUBSOLVE = os.path.join(_HERE, "_cpsat_subsolve.py")
SCALE = 1000                                   # ms -> integer us, as cpsat_scheduler

_CLIENT = None                                 # one client (one budget) per process = per solve
_SYSTEM = "Answer the request in the user turn directly. No tools are available."
_SOLVE = None                                  # per-solve record


# ------------------------------------------------------------------------------------------------ configuration
def _env(k, d=None):
    v = os.environ.get(k)
    return d if v in (None, "") else v


def _client():
    global _CLIENT
    if _CLIENT is None:
        from claude_code_client import ClaudeCodeClient
        runs = _runs_dir()
        # XPURT_AGENT_CALL_LOG (hw-suite): a per-solve call log (the suite's ledger reads it); default runs/calls.jsonl
        _CLIENT = ClaudeCodeClient(model=_env("XPURT_AGENT_MODEL", "opus"),
                                   log_path=_env("XPURT_AGENT_CALL_LOG", os.path.join(runs, "calls.jsonl")),
                                   max_usd=float(_env("XPURT_AGENT_MAX_USD", "5")), effort=_env("XPURT_AGENT_EFFORT"),
                                   workdir=os.path.join(runs, "_cwd"))
    return _CLIENT


def _runs_dir():
    d = _env("XPURT_AGENT_RUNS")
    if not d:
        raise RuntimeError("agent solver: set XPURT_AGENT_RUNS (transcripts and caches live outside the repo)")
    os.makedirs(d, exist_ok=True)
    return d


def _template():
    p = _env("XPURT_AGENT_PROMPT")
    if not p or not os.path.exists(p):
        raise RuntimeError("agent solver: set XPURT_AGENT_PROMPT to the prompt template (kept outside the repo)")
    return open(p).read()


def _sha(s):
    return hashlib.sha256(s.encode()).hexdigest()[:16]


# ------------------------------------------------------------------------------------------------ problem
# machine numbering: every machine kind of the spec's hardware.machines gets a block of consecutive numbers, cpu_p
# first, then cpu_e, then the other kinds in the spec's order (K1 4 + 4: CPU_P#i -> i, CPU_E#i -> 4 + i, unchanged;
# K3 device model 8 + 8; accelerator kinds such as htp / gpu follow). Set by Problem().
_NP, _NH = 4, 8
_OFF = {"CPU_P": 0, "CPU_E": 4}


def _set_machines(mach):
    global _NP, _NH, _OFF
    kinds = sorted(mach, key=lambda k: (k.lower() != "cpu_p", k.lower() != "cpu_e", list(mach).index(k)))
    off, o = {}, 0
    for k in kinds:
        off[k.upper()] = o
        o += int(mach[k])
    _OFF, _NH = off, o
    _NP = off.get("CPU_E", int(mach.get("cpu_p", 4)))


def _hart(m):
    k, i = str(m).split("#")
    return int(i) + _OFF.get(k.upper(), _NP)


def _team_name(combo):
    hs = sorted(_hart(m) for m in combo)
    # more than 10 harts: '.'-separated names ("8.9.10.11"), single digits concatenated otherwise ("0123")
    return (".".join if _NH > 10 else "".join)(str(h) for h in hs)


# hw-suite H9 (d): machine naming for boards other than the K1. "k1" = the original hart digits (CPU_P#i -> i,
# CPU_E#i -> 4 + i; only meaningful for <= 4 cores per kind of CPU_P / CPU_E); "generic" = a kind letter plus the core
# indices, e.g. X0123 (XPURT_AGENT_KINDS maps kinds to letters, e.g. "CPU_P=X,CPU_E=A"; default P / E / H / G); a
# cross-kind group is joined with '+'. XPURT_AGENT_NAMING=k1|generic|auto (auto: k1 iff every machine is CPU_P / CPU_E
# with index < 4, the K1 eval layout; else generic).
_DEFAULT_LETTERS = {"CPU_P": "P", "CPU_E": "E", "HTP": "H", "GPU": "G"}


def _kind_letters():
    L = dict(_DEFAULT_LETTERS)
    for kv in (_env("XPURT_AGENT_KINDS", "") or "").split(","):
        if "=" in kv:
            k, v = kv.split("=", 1)
            L[k.strip().upper()] = v.strip()
    return L


def _naming(machines):
    mode = (_env("XPURT_AGENT_NAMING", "auto") or "auto").lower()
    if mode in ("k1", "generic"):
        return mode
    ok = all(str(m).split("#")[0] in ("CPU_P", "CPU_E") and int(str(m).split("#")[1]) < 4 for m in machines)
    return "k1" if ok else "generic"


def _mlabel(m, letters):
    k, i = str(m).split("#")
    return letters.get(k, k[:1]) + i


def _team_name_generic(combo, letters):
    by = collections.OrderedDict()
    for m in sorted(combo, key=lambda x: (str(x).split("#")[0], int(str(x).split("#")[1]))):
        k, i = str(m).split("#")
        by.setdefault(k, []).append(int(i))
    return "+".join(letters.get(k, k[:1]) + "".join(str(i) for i in sorted(v)) for k, v in by.items())


class Problem:
    """A solver instance in agent terms: networks -> instances (jobs) -> op groups, teams = machine combinations."""

    def __init__(self, workload, spec):
        from schedule_decoder import DecoderContext
        self.w, self.spec = workload, spec
        self.ctx = c = DecoderContext(workload)
        _set_machines((spec.get("hardware") or {}).get("machines") or {"cpu_p": 4, "cpu_e": 4})
        self.n_harts = _NH
        # specs without hyperperiod_ms (e.g. the FireSim vsros_fs cells): the longest periodic span
        self.H = float(spec.get("hyperperiod_ms") or max(
            [float(v.get("period") or 0) * int(v.get("num_instances") or 1) for v in spec["networks"].values()]
            + [float(getattr(workload, "hyperperiod", 0) or 0)]))
        caps = ((spec.get("hardware") or {}).get("util_cap")) or {}
        self.cap = float(_env("XPURT_AGENT_CAP", max(caps.values()) if isinstance(caps, dict) and caps else 0.91))
        self.nets = spec["networks"]
        names = sorted(self.nets, key=len, reverse=True)
        self.naming = _naming(c.machines)
        if self.naming == "k1":
            self.teams = [_team_name(cb) for cb in c.combos]
            self.hart = _hart
            self.harts = list(range(8))
            self.hlabel = {h: f"h{h}" for h in self.harts}
        else:
            lt = _kind_letters()
            self.letters = lt
            self.teams = [_team_name_generic(cb, lt) for cb in c.combos]
            mi = {str(m): j for j, m in enumerate(c.machines)}
            self.hart = lambda m, _mi=mi: _mi[str(m)]
            self.harts = list(range(len(c.machines)))
            self.hlabel = {j: _mlabel(m, lt) for j, m in enumerate(c.machines)}
        if len(set(self.teams)) != len(self.teams):
            raise RuntimeError(f"agent solver: team names collide ({self.naming} naming): {self.teams}")
        self.team_idx = {t: k for k, t in enumerate(self.teams)}
        self.jobs = collections.OrderedDict()
        self.op_job, self.op_group = [None] * c.n, [0] * c.n
        for i, op in enumerate(c.ops):
            jn = workload.job_names[op.job_id]
            # periodic instances are <net><k>; a non-periodic (one-shot) network's job is the network name itself
            net = jn if jn in self.nets else next((x for x in names if jn.startswith(x) and jn[len(x):].isdigit()), None)
            if net is None:
                raise RuntimeError(f"agent solver: job {jn} matches no network")
            J = self.jobs.setdefault(jn, {"net": net, "inst": int(jn[len(net):] or 0), "ops": []})
            self.op_group[i] = len(J["ops"])
            J["ops"].append(i)
            self.op_job[i] = jn
        bad = 10.0 * self.H                       # priced-out options (XPURT_UNSUPPORTED_PENALTY_MS) are not usable
        self.usable = [[k for k in range(c.n_combos) if np.isfinite(c.dur[i, k]) and c.dur[i, k] < bad]
                       for i in range(c.n)]
        self.by_net = collections.OrderedDict()
        for jn, J in self.jobs.items():
            self.by_net.setdefault(J["net"], {})[J["inst"]] = jn
        self.edges = [dict(e) for e in (spec.get("edges") or [])]

    def release(self, jn):
        J = self.jobs[jn]
        v = self.nets[J["net"]]
        P = float(v.get("period") or self.H)
        return float(v.get("phase", v.get("start_time", 0.0)) or 0.0) + J["inst"] * P

    def deadline(self, jn):
        v = self.nets[self.jobs[jn]["net"]]
        return self.release(jn) + float(v.get("window_duration") or v.get("period") or self.H)

    def _show_teams(self, teams_ok):
        """generic naming: per kind, the 1-wide team on core 0 and the widest team holding core 0 that the net can use"""
        kinds = collections.OrderedDict()
        for k in teams_ok:
            cb = [str(m) for m in self.ctx.combos[k]]
            ks = {m.split("#")[0] for m in cb}
            if len(ks) == 1 and any(m.endswith("#0") for m in cb):
                kinds.setdefault(ks.pop(), []).append(k)
        res = []
        for kind, ks in kinds.items():
            ks = sorted(ks, key=lambda k: len(self.ctx.combos[k]))
            res += [self.teams[ks[0]]] + ([self.teams[ks[-1]]] if len(ks) > 1 else [])
        return tuple(res)

    def _partial_lines(self, ops, teams_ok):
        """teams usable on some but not all op groups of a many-group net (e.g. FireSim Gemmini M teams of mixed nets):
        one line per shown team with its usable group ranges and per-group times (SW-a fix; lines are only added)"""
        part = [k for k in range(self.ctx.n_combos) if k not in teams_ok and any(k in self.usable[i] for i in ops)]
        if not part:
            return []
        if self.naming == "k1":
            names = [tn for tn in ("01", "0123", "45", "4567") if self.team_idx.get(tn) in part]
        else:
            names = list(self._show_teams(part))
        out = []
        for tn in names:
            k = self.team_idx[tn]
            gs = [g for g, i in enumerate(ops) if k in self.usable[i]]
            runs, a = [], gs[0]
            for p_, q in zip(gs, gs[1:] + [None]):
                if q != p_ + 1:
                    runs.append((a, p_))
                    a = q
            out.append(f"    groups usable at {tn} ({len(gs)} of {len(ops)}; the other groups cannot run on {tn}): "
                       + "; ".join((f"{x}..{y}: " if y > x else f"{x}: ")
                                   + " ".join(f"{self.ctx.dur[ops[g], k]:.1f}" for g in range(x, y + 1))
                                   for x, y in runs))
        return out

    # -------------------------------------------------------------------------------------------- serialiser
    def serialise(self):
        c, L = self.ctx, []
        if self.naming == "k1":
            L.append(f"HYPERPERIOD {self.H:g} ms (the table repeats; nothing may cross {self.H:g} ms). "
                     f"PER-HART CAP {self.cap:g}: busy time per hart <= {self.cap * self.H:.1f} ms.")
            L.append("HARTS 0-3 = cluster C (CPU_P#0-3; the only cluster with the int8 IME unit), "
                     "4-7 = cluster E (CPU_E#0-3). A team is named by its harts, e.g. '01', '4567', '01234567'.")
        else:
            L.append(f"HYPERPERIOD {self.H:g} ms (the table repeats; nothing may cross {self.H:g} ms). "
                     f"PER-MACHINE CAP {self.cap:g}: busy time per machine <= {self.cap * self.H:.1f} ms.")
            kinds = collections.OrderedDict()
            for m in c.machines:
                kinds.setdefault(str(m).split("#")[0], []).append(str(m))
            L.append("MACHINES: " + "; ".join(
                f"{self.letters.get(k, k[:1])}{min(int(x.split('#')[1]) for x in v)}-"
                f"{self.letters.get(k, k[:1])}{max(int(x.split('#')[1]) for x in v)} = {k} ({len(v)})"
                for k, v in kinds.items())
                + ". A team is named by its kind letter and core indices (e.g. "
                + ", ".join(repr(t) for t in self.teams[:1] + [x for x in self.teams if len(x) > 2][:2])
                + "); a k-wide team charges its duration to each of its k machines.")
        L.append("TEAMS offered: " + " ".join(self.teams))
        tv = collections.Counter()
        for a in range(len(c.machines)):
            for b in range(len(c.machines)):
                if a != b:
                    ca, cb = c.machines[a].split("#")[0], c.machines[b].split("#")[0]
                    tv[(("same cluster" if ca == cb else "cluster change") if self.naming == "k1" else
                        ("same kind" if ca == cb else "kind change"), round(float(c.transfer[a][b]), 4))] += 1
        L.append(f"HAND-OFF between consecutive op groups of one job (by first {'hart' if self.naming == 'k1' else 'machine'}"
                 f" of the two teams): same first {'hart' if self.naming == 'k1' else 'machine'} 0; "
                 + "; ".join(f"{k} {v:g} ms" for k, v in sorted(tv)) + ". Each op group is one dispatch.")
        L.append("NETWORKS (instance k released at k x period, must end by release + window; durations in ms):")
        for net, insts in self.by_net.items():
            v = self.nets[net]
            j0 = insts[min(insts)]
            ops = self.jobs[j0]["ops"]
            ng = len(ops)
            P = float(v.get("period") or self.H)
            W = float(v.get("window_duration") or P)
            head = f"- {net}: period {P:g}, window {W:g}, {len(insts)} instance(s), {ng} op group(s) per instance"
            teams_ok = [k for k in range(c.n_combos) if all(k in self.usable[i] for i in ops)]
            if ng == 1:
                L.append(head + "; duration by team: "
                         + " ".join(f"{self.teams[k]}:{c.dur[ops[0], k]:.2f}" for k in teams_ok))
                continue
            L.append(head + "; whole-instance time by team: "
                     + " ".join(f"{self.teams[k]}:{float(np.sum(c.dur[ops, k])):.1f}" for k in teams_ok))
            if ng >= 6:
                for tn in (("01", "0123", "45", "4567") if self.naming == "k1" else self._show_teams(teams_ok)):
                    k = self.team_idx.get(tn)
                    if k is not None and k in teams_ok:
                        L.append(f"    groups 0..{ng - 1} at {tn}: " + " ".join(f"{c.dur[i, k]:.1f}" for i in ops))
                L += self._partial_lines(ops, teams_ok)
            else:
                for g, i in enumerate(ops):
                    L.append(f"    group {g}: " + " ".join(f"{self.teams[k]}:{c.dur[i, k]:.2f}" for k in self.usable[i]))
        if self.edges:
            L.append("FRAME EDGES (instance k of 'to' starts after instance k - lag of 'from' ended): "
                     + "; ".join(f"{e['from']} -> {e['to']} lag {int(e.get('lag', 0) or 0)}" for e in self.edges))
        ht = 0.0
        for jn, J in self.jobs.items():
            ht += sum(min(c.dur[i, k] * len(c.combos[k]) for k in self.usable[i]) for i in J["ops"])
        if self.naming == "k1":
            L.append(f"HART-TIME LOWER BOUND: cheapest-team hart-time {ht:.0f} ms of {8 * self.cap * self.H:.0f} ms "
                     f"under the cap on 8 harts ({ht / (8 * self.H):.3f} of 8 x H).")
        else:
            nm = len(c.machines)
            L.append(f"MACHINE-TIME LOWER BOUND: cheapest-team machine-time {ht:.0f} ms of {nm * self.cap * self.H:.0f} ms "
                     f"under the cap on {nm} machines ({ht / (nm * self.H):.3f} of {nm} x H; every op group on its "
                     f"cheapest team in machine-time, ignoring which kinds can run it).")
        pf = _pair_table()
        if pf:
            L.append("MEASURED CO-RUN FACTORS (p95 board / planned; victim | co-runner on the same cluster; informative, "
                     "the plan uses the board-safe costs above): "
                     + "; ".join(f"{v}|{co} {d['factor']:.2f}" for v, t in sorted(pf.items())
                                 for co, d in sorted((t.get("same") or {}).items()) if co != "-" and d.get("factor", 1) > 1.05))
        return "\n".join(L)


def _pair_table():
    """measured pairwise co-run factors (k1-gran pair_table.py JSON, XPURT_PAIR_FACTORS), serialised for the agent only"""
    p = _env("XPURT_PAIR_FACTORS")
    if not p or not os.path.exists(p):
        return None
    with open(p) as f:
        return json.load(f).get("factors")


def walker_replay(P, t, combo, overrun=None):
    """naive time-triggered walker replay: each hart runs its dispatches in planned order; a dispatch starts at its
    planned start or later, when all its harts have finished their earlier entries, its job's previous op group has
    ended and its frame-edge producer has ended; every duration is scaled by `overrun` (XPURT_AGENT_SIM_OVERRUN,
    default 1.05). -> jobs ending past their deadline, with the delay"""
    c = P.ctx
    f = float(overrun or _env("XPURT_AGENT_SIM_OVERRUN", "1.05"))
    order = sorted(range(c.n), key=lambda i: (float(t[i]), i))
    hart_free = collections.defaultdict(float)
    end = {}
    job_end = {}
    prod = {}
    for ed in P.edges:
        lag = int(ed.get("lag", 0) or 0)
        for k, jn in P.by_net.get(ed["to"], {}).items():
            src = P.by_net.get(ed["from"], {}).get(k - lag)
            if src is not None:
                prod.setdefault(jn, []).append(src)
    first_done = {}
    pending = list(order)
    # producers can sit later in planned order than a consumer's first group only if the plan is wrong; one pass
    for i in pending:
        k = int(combo[i])
        jn = P.op_job[i]
        s = float(t[i])
        hs = [P.hart(m) for m in c.combos[k]]
        s = max([s] + [hart_free[h] for h in hs])
        g = P.op_group[i]
        if g > 0:
            s = max(s, end.get(P.jobs[jn]["ops"][g - 1], s))
        else:
            for src in prod.get(jn, []):
                s = max(s, job_end.get(src, s))
        e = s + f * float(c.dur[i, k])
        end[i] = e
        for h in hs:
            hart_free[h] = e
        if g == len(P.jobs[jn]["ops"]) - 1:
            job_end[jn] = e
    late = [(jn, job_end[jn] - P.deadline(jn)) for jn in P.jobs if job_end.get(jn, 0) > P.deadline(jn) + 1e-6]
    return {"overrun": f, "n_late": len(late), "late_nets": dict(collections.Counter(P.jobs[j]["net"] for j, _ in late)),
            "worst_ms": round(max((x for _, x in late), default=0.0), 2)}


# ------------------------------------------------------------------------------------------------ proposal
def parse_proposal(text):
    """the last fenced ```json block of the reply, else the outermost {...}"""
    blocks = re.findall(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.S)
    cands = blocks[::-1] if blocks else []
    if not cands:
        a, b = text.find("{"), text.rfind("}")
        if a >= 0 and b > a:
            cands = [text[a:b + 1]]
    for s in cands:
        try:
            return json.loads(s)
        except json.JSONDecodeError:
            continue
    raise ValueError("no JSON object in the reply")


def _sel(spec, n, what):
    """selector -> sorted index list: int, [ints], 'all', 'a-b', 'even', 'odd', {'every': m, 'offset': r}"""
    if spec is None or spec == "all":
        return list(range(n))
    if isinstance(spec, bool):
        raise ValueError(f"{what}: bad selector {spec!r}")
    if isinstance(spec, int):
        return [spec]
    if isinstance(spec, list):
        out = []
        for x in spec:
            out += _sel(x, n, what)
        return sorted(set(out))
    if isinstance(spec, dict) and "every" in spec:
        m, r = int(spec["every"]), int(spec.get("offset", 0))
        return [k for k in range(n) if k % m == r % m]
    if isinstance(spec, str):
        s = spec.strip()
        if s == "even":
            return list(range(0, n, 2))
        if s == "odd":
            return list(range(1, n, 2))
        if re.fullmatch(r"\d+", s):
            return [int(s)]
        mm = re.fullmatch(r"(\d+)\s*-\s*(\d+)", s)
        if mm:
            return list(range(int(mm.group(1)), int(mm.group(2)) + 1))
    raise ValueError(f"{what}: bad selector {spec!r}")


def validate(P, prop):
    """-> (allowed[op] list of combos, window[op] [lo_us, hi_us] or None, errors, warnings)"""
    c = P.ctx
    allowed, window = [None] * c.n, [None] * c.n
    errs, warns = [], []
    rules = prop.get("assign")
    if not isinstance(rules, list) or not rules:
        return allowed, window, ["'assign' must be a non-empty list of rules"], warns
    for ri, r in enumerate(rules):
        tag = f"rule {ri}"
        if not isinstance(r, dict):
            errs.append(f"{tag}: not an object")
            continue
        net = r.get("net") or r.get("job")
        if net not in P.by_net:
            errs.append(f"{tag}: unknown network {net!r} (networks: {', '.join(P.by_net)})")
            continue
        insts = P.by_net[net]
        try:
            ks = _sel(r.get("inst", "all"), len(insts), f"{tag} inst")
        except ValueError as e:
            errs.append(str(e))
            continue
        ks = [k for k in ks if k in insts]
        mode = [m for m in ("team", "cycle", "choice") if m in r]
        if len(mode) > 1:
            errs.append(f"{tag}: give one of team / cycle / choice")
            continue
        names = None
        if mode:
            v = r[mode[0]]
            names = [v] if isinstance(v, str) else list(v) if isinstance(v, list) else None
            if not names or any(not isinstance(t, str) for t in names):
                errs.append(f"{tag}: {mode[0]} must be a team name or a list of team names")
                continue
            unk = [t for t in names if t not in P.team_idx]
            if unk:
                errs.append(f"{tag}: unknown team(s) {unk} (offered: {' '.join(P.teams)})")
                continue
        win = r.get("window")
        rwin = r.get("rel_window")
        for pos, k in enumerate(ks):
            jn = insts[k]
            ops = P.jobs[jn]["ops"]
            try:
                gs = _sel(r.get("groups", "all"), len(ops), f"{tag} groups")
            except ValueError as e:
                errs.append(str(e))
                break
            for g in gs:
                if g >= len(ops):
                    errs.append(f"{tag}: {jn} has {len(ops)} groups, got group {g}")
                    break
                i = ops[g]
                if names is not None:
                    if mode[0] == "cycle":
                        want = [P.team_idx[names[pos % len(names)]]]
                    else:
                        want = [P.team_idx[t] for t in names]
                    ok = [k_ for k_ in want if k_ in P.usable[i]]
                    if not ok:
                        errs.append(f"{tag}: {jn} group {g} cannot run on {[P.teams[x] for x in want]} "
                                    f"(usable: {' '.join(P.teams[x] for x in P.usable[i])})")
                        continue
                    if len(ok) < len(want):
                        warns.append(f"{tag}: {jn} group {g}: dropped unusable {[P.teams[x] for x in want if x not in ok]}")
                    allowed[i] = ok
                lo = hi = None
                if isinstance(win, list) and len(win) == 2:
                    lo, hi = win
                if isinstance(rwin, list) and len(rwin) == 2:
                    rel = P.release(jn)
                    lo = None if rwin[0] is None else rel + float(rwin[0])
                    hi = None if rwin[1] is None else rel + float(rwin[1])
                if lo is not None or hi is not None:
                    window[i] = [None if lo is None else int(round(float(lo) * SCALE)),
                                 None if hi is None else int(round(float(hi) * SCALE))]
    open_ops = [i for i in range(c.n) if allowed[i] is None]
    if open_ops:
        warns.append(f"{len(open_ops)} op(s) not assigned (solver chooses among all their teams; slower, e.g. "
                     + ", ".join(sorted({P.op_job[i] for i in open_ops})[:6]) + ")")
        for i in open_ops:
            allowed[i] = list(P.usable[i])
    if len(warns) > 12:
        warns = warns[:12] + [f"... {len(warns) - 12} more"]
    return allowed, window, errs[:20], warns


# ------------------------------------------------------------------------------------------------ subsolve
def subsolve(P, allowed, window, time_limit=None, hint=None):
    from cpsat_scheduler import build_payload, cpsat_available, solve_lock
    py = cpsat_available()
    if py is None:
        raise RuntimeError("agent solver: no interpreter with ortools (XPURT_CPSAT_PYTHON)")
    tl = float(time_limit or _env("XPURT_AGENT_SUB_S", "30"))
    m = build_payload(P.ctx, time_limit=tl, restrict_to_nonperiodic=getattr(P, "restrict_to_nonperiodic", True),
                      workers=int(_env("XPURT_AGENT_SUB_WORKERS", "4")))
    m.update(allowed=allowed, window=window, H=int(round(P.H * SCALE)),
             job_last=[J["ops"][-1] for J in P.jobs.values()],
             cap_us=int(P.cap * P.H * SCALE) if any(len(a) > 1 for a in allowed) else None)
    if hint is not None:
        m["hint_start"] = [int(round(x * SCALE)) for x in hint]
    with tempfile.TemporaryDirectory() as td:
        a, b = os.path.join(td, "m.json"), os.path.join(td, "s.json")
        json.dump(m, open(a, "w"))
        with solve_lock():
            pr = subprocess.run([py, _SUBSOLVE, a, b], capture_output=True, text=True, timeout=tl + 300)
        if pr.returncode != 0 or not os.path.exists(b):
            raise RuntimeError(f"subsolve failed rc={pr.returncode}: {pr.stderr[-600:]}")
        return json.load(open(b))


def to_t_alpha(P, start_us, combo):
    t = np.asarray(start_us, dtype=float) / SCALE
    alpha = np.zeros((P.ctx.n, P.ctx.n_combos))
    for i, k in enumerate(combo):
        alpha[i, int(k)] = 1.0
    return t, alpha


def dispatches(P, t, combo):
    """the table in the XPU-RT schedule format (enough for the checkers)"""
    c, D = P.ctx, {}
    for i, op in enumerate(c.ops):
        k = int(combo[i])
        jn = P.op_job[i]
        D[op.operation_name] = {"job_name": jn, "module_name": op.operation_name,
                                "hardware_target": "+".join(c.combos[k]), "start_time": round(float(t[i]), 4),
                                "duration": round(float(c.dur[i, k]), 4),
                                "release_us": round(P.release(jn) * 1e3, 1) if P.op_group[i] == 0 else None,
                                "deadline_ms": round(P.deadline(jn), 4)}
    return D


def outer_A(P, t, combo):
    """outer-chain makespan of a table: max end over the one-shot (aperiodic) jobs' ops (job name = network name); all ops if none"""
    c = P.ctx
    ends = [float(t[i]) + float(c.dur[i, int(combo[i])]) for i in range(c.n) if P.op_job[i] in P.nets]
    if not ends:
        ends = [float(t[i]) + float(c.dur[i, int(combo[i])]) for i in range(c.n)]
    return max(ends)


def seed_reference(P, path):
    """XPURT_AGENT_SEED_TABLE -> (t, combo, chk, A, text) or None: the reference table mapped onto P's ops / teams"""
    try:
        D = json.load(open(path))["dispatches"]
    except Exception as e:
        print(f"  agent: seed table {path} unreadable ({e})", flush=True)
        return None
    c = P.ctx
    cmap = {"+".join(sorted(str(m) for m in cb)): k for k, cb in enumerate(c.combos)}
    t = np.zeros(c.n); combo = [0] * c.n; hit = 0
    for i, op in enumerate(c.ops):
        d = D.get(op.operation_name)
        if d is None:
            continue
        k = cmap.get("+".join(sorted(str(d["hardware_target"]).split("+"))))
        if k is None:
            continue
        t[i] = float(d["start_time"]); combo[i] = k; hit += 1
    if hit < c.n:
        print(f"  agent: seed table covers {hit}/{c.n} ops; not used", flush=True)
        return None
    chk = check(P, t, combo)
    A = outer_A(P, t, combo)
    txt = (f"REFERENCE TABLE (a known table of this exact problem from another solver, given as context; beat its A "
           f"if you can): outer-chain makespan A = {A:.2f} ms, checker " + ("FEASIBLE" if chk["ok"] else "NOT feasible")
           + f", max util {chk['max_util']:.3f}\nGANTT:\n" + gantt_text(P, t, combo))
    return t, combo, chk, A, txt


# ------------------------------------------------------------------------------------------------ checker
def check(P, t, combo):
    """overlap per hart, [0, H], windows, group order, frame edges (lag), per-hart cap; planned misses (util_cap);
    naive walker replay (walker_replay; informative)"""
    import util_cap
    c, EPS = P.ctx, 1e-6
    D = dispatches(P, t, combo)
    viol, late = [], []
    busy = collections.defaultdict(list)
    end = {}
    for i in range(c.n):
        k = int(combo[i])
        s, e = float(t[i]), float(t[i] + c.dur[i, k])
        if s < -EPS or e > P.H + EPS:
            viol.append(f"{c.ops[i].operation_name}: outside [0, H] ({s:.2f}-{e:.2f})")
        for m in c.combos[k]:
            busy[P.hart(m)].append((s, e, i))
    for h, Lh in busy.items():
        Lh.sort()
        for (s1, e1, i1), (s2, e2, i2) in zip(Lh, Lh[1:]):
            if s2 < e1 - EPS:
                viol.append(f"{'hart ' + str(h) if P.naming == 'k1' else P.hlabel[h]}: {P.op_job[i1]} g{P.op_group[i1]} overlaps {P.op_job[i2]} g{P.op_group[i2]}")
    for jn, J in P.jobs.items():
        ops = J["ops"]
        for a, b in zip(ops, ops[1:]):
            if t[b] < t[a] + c.dur[a, int(combo[a])] - EPS:
                viol.append(f"{jn}: group {P.op_group[b]} starts before group {P.op_group[a]} ends")
        s0 = float(t[ops[0]])
        e1 = float(t[ops[-1]] + c.dur[ops[-1], int(combo[ops[-1]])])
        end[(J["net"], J["inst"])] = (s0, e1)
        if s0 < P.release(jn) - EPS:
            viol.append(f"{jn}: starts {s0:.2f} before release {P.release(jn):.2f}")
        if e1 > P.deadline(jn) + EPS:
            late.append((jn, e1 - P.deadline(jn)))
    for ed in P.edges:
        lag = int(ed.get("lag", 0) or 0)
        for (n, k), (s, e) in end.items():
            if n != ed["to"] or k - lag < 0:
                continue
            p = end.get((ed["from"], k - lag))
            if p is None or s < p[1] - EPS:
                viol.append(f"edge {ed['from']}{k - lag} -> {n}{k}: starts {s:.2f} before the producer ends")
    util = {h: sum(e - s for s, e, _ in busy.get(h, [])) / P.H for h in P.harts}
    over = {h: (u - P.cap) * P.H for h, u in util.items() if u > P.cap + 1e-9}
    nm = util_cap.planned_misses(D, P.spec)
    out = {"ok": not viol and not late and not over and nm == 0, "violations": viol, "late": late,
           "late_ms": sum(x for _, x in late), "util": util, "over_ms": over, "planned_misses": nm,
           "max_util": max(util.values()), "n_dispatches": len(D)}
    out["replay"] = walker_replay(P, t, combo)           # informative only (not part of the score)
    if _env("XPURT_PAIR_FACTORS"):
        # k1-gran Q623 (opt-in): the measured pairwise co-run factors are an acceptance rule in the util-cap ladder
        # (run_xpurt_schedule.schedule_with_util_cap), so they are part of feasibility and of the score here as well
        import pair_factors
        pr = pair_factors.check(D, P.spec, pair_factors.load(), cap=P.cap,
                                stu_margin_ms=float(_env("XPURT_PAIR_STU_MARGIN_MS", "3")))
        pl = [(x["job"], x["end"] - (x["deadline"] - x["margin"]), x["factor"], x["pairs"]) for x in pr["late"]]
        out["pair"] = {"ok": pr["ok"], "n_late": pr["n_late"], "late": pl, "late_ms": sum(max(0.0, d) for _, d, _, _ in pl),
                       "span_ms": pr["span_ms"]}
        out["ok"] = out["ok"] and pr["ok"]
    out["score"] = out["late_ms"] + 10.0 * sum(over.values()) + 100.0 * len(viol)
    if "pair" in out:
        out["score"] += out["pair"]["late_ms"] + 1.0 * out["pair"]["n_late"] + max(0.0, out["pair"]["span_ms"] - P.H)
    return out


def gantt_text(P, t, combo, min_ms=15.0, gap_ms=60.0):
    """per hart: runs of one job on one team (gaps < gap_ms filled by other work merged), with group range and times;
    periodic short jobs (> 4 instances) as counts per team"""
    c = P.ctx
    rows = collections.defaultdict(list)
    for i in range(c.n):
        k = int(combo[i])
        for m in c.combos[k]:
            rows[P.hart(m)].append((float(t[i]), float(t[i] + c.dur[i, k]), i, P.teams[k]))
    L = []
    for h in P.harts:
        R = sorted(rows.get(h, []))
        segs, small = [], collections.Counter()
        for s, e, i, tm in R:
            jn = P.op_job[i]
            net = P.jobs[jn]["net"]
            if len(P.by_net[net]) > 4:
                small[f"{net}@{tm}"] += 1
                continue
            if segs and segs[-1][0] == jn and segs[-1][4] == tm and s - segs[-1][2] < gap_ms:
                segs[-1][2] = e
                segs[-1][3] = P.op_group[i]
            else:
                segs.append([jn, P.op_group[i], e, P.op_group[i], tm, s])
        parts = []
        for jn, g0, e, g1, tm, s in segs:
            gr = f"[g{g0}-{g1}]" if len(P.jobs[jn]["ops"]) > 1 else ""
            parts.append(f"{jn}{gr}@{tm} {s:.0f}-{e:.0f}")
        busy = sum(e - s for s, e, _, _ in R)
        L.append(f"{P.hlabel[h]} busy {busy:.0f} ms: " + " | ".join(parts)
                 + ("  + periodic: " + ", ".join(f"{n} x{v}" for n, v in small.items()) if small else ""))
    return "\n".join(L)


def feedback(P, rnd, prop, errs, warns, sub, chk, gtxt):
    L = [f"ROUND {rnd}: " + ("FEASIBLE (checker passes)" if chk and chk["ok"] else "NOT FEASIBLE")
         + (f", score {chk['score']:.1f} (0 = feasible; summed lateness ms + 10 x cap excess ms + 100 x other violations"
            + (" + co-run replay lateness ms + 1 per co-run-late job)" if "pair" in chk else ")")
            if chk else "")]
    if errs:
        L.append("VALIDATION ERRORS: " + " | ".join(errs))
    if warns:
        L.append("warnings: " + " | ".join(warns))
    if sub:
        L.append(f"subsolve: {sub['status']} in {sub['wall']:.1f} s")
    if chk:
        lt = sorted(chk["late"], key=lambda x: -x[1])
        if lt:
            per = collections.Counter(P.jobs[j]["net"] for j, _ in lt)
            L.append(f"late jobs {len(lt)} ({', '.join(f'{n} x{v}' for n, v in per.items())}), summed {chk['late_ms']:.1f} ms; "
                     "worst: " + ", ".join(f"{j} +{x:.1f}" for j, x in lt[:12]))
        L.append(f"per-{'hart' if P.naming == 'k1' else 'machine'} busy ms (cap " + f"{P.cap * P.H:.0f}" + "): "
                 + " ".join(f"{P.hlabel[h]}:{u * P.H:.0f}" + ("(OVER)" if h in chk["over_ms"] else "") for h, u in chk["util"].items()))
        if chk["violations"]:
            L.append(f"other violations {len(chk['violations'])}: " + " | ".join(chk["violations"][:8]))
        if "pair" in chk:
            pc = chk["pair"]
            per = collections.Counter(P.jobs[j]["net"] for j, *_ in pc["late"])
            L.append(f"MEASURED CO-RUN REPLAY (acceptance rule: every job re-timed by the walker with its measured p50 "
                     f"pairwise co-run factor, its own end checked at p95; the student must end "
                     f"{_env('XPURT_PAIR_STU_MARGIN_MS', '3')} ms before its deadline): "
                     + ("ok" if pc["ok"] else f"{pc['n_late']} late ({', '.join(f'{n} x{v}' for n, v in per.items())}), "
                        f"summed {pc['late_ms']:.1f} ms, span {pc['span_ms']:.0f} ms; worst: "
                        + ", ".join(f"{j} +{d:.1f} (x{f:.2f}, same-cluster co-runners {'+'.join(pp[0]) if pp else '-'})"
                                    for j, d, f, pp in sorted(pc["late"], key=lambda x: -x[1])[:10])))
        rp = chk["replay"]
        L.append(f"naive walker replay (every duration x {rp['overrun']:g}, time-triggered, in plan order): "
                 f"{rp['n_late']} late jobs {rp['late_nets']}, worst +{rp['worst_ms']} ms (informative, not scored)")
        L.append(f"dispatches {chk['n_dispatches']}, max {'hart' if P.naming == 'k1' else 'machine'} util {chk['max_util']:.3f}")
    if gtxt:
        L.append(f"GANTT (per {'hart' if P.naming == 'k1' else 'machine'}; job[groups]@team start-end ms):\n" + gtxt)
    return "\n".join(L)


# ------------------------------------------------------------------------------------------------ the loop
def _prompt(problem_txt, history, previous):
    T = _template()
    return T.replace("{problem}", problem_txt).replace("{history}", history or "(first round: no attempts yet)") \
        .replace("{previous}", previous or "(none)")


def _history_text(hist, best):
    if not hist:
        return ""
    out = []
    if best is not None and best is not hist[-1]:
        out.append(f"BEST SO FAR (round {best['round']}):\nproposal: {json.dumps(best['proposal'], separators=(',', ':'))}\n"
                   + best["feedback"])
    out.append(f"LAST ATTEMPT (round {hist[-1]['round']}):\nproposal: "
               f"{json.dumps(hist[-1]['proposal'], separators=(',', ':'))}\n" + hist[-1]["feedback"])
    older = [h for h in hist[:-1] if best is None or h is not best]
    if older:
        out.append("EARLIER ROUNDS: " + "; ".join(f"r{h['round']} score {h['score']:.1f} ({h.get('note', '')[:120]})"
                                                   for h in older))
    return "\n\n".join(out)


def _record(**kw):
    global _SOLVE
    if _SOLVE is None:
        runs = _runs_dir()
        sid = time.strftime("%Y%m%d-%H%M%S") + f"-{os.getpid()}"
        _SOLVE = {"solve_id": sid, "dir": os.path.join(runs, "solves", sid), "steps": [], "t0": time.time(),
                  "model": _env("XPURT_AGENT_MODEL", "opus"), "max_usd": float(_env("XPURT_AGENT_MAX_USD", "5"))}
        os.makedirs(_SOLVE["dir"], exist_ok=True)
    if kw:
        _SOLVE["steps"].append(kw)
    _SOLVE["wall_s"] = round(time.time() - _SOLVE["t0"], 1)
    if _CLIENT is not None:
        _SOLVE["cost_usd"] = round(_CLIENT.budget.cumulative_cost_usd, 4)
    json.dump({k: v for k, v in _SOLVE.items() if k != "t0"}, open(os.path.join(_SOLVE["dir"], "solve.json"), "w"),
              indent=1)
    return _SOLVE


def agent_solve(P, step_name):
    """the agent loop on one solver instance; -> best dict (t, combo, chk, ...) or None"""
    rec = _record()
    problem_txt = P.serialise()
    tmpl = _template()
    model = _env("XPURT_AGENT_MODEL", "opus")
    key = _sha(problem_txt) + "-" + _sha(model) + "-" + _sha(tmpl)
    if _env("XPURT_AGENT_REP"):                 # replicate tag: an independent run (own cache) of the same solve
        key += "-rep" + re.sub(r"[^A-Za-z0-9]", "", _env("XPURT_AGENT_REP"))
    cache = os.path.join(_runs_dir(), "cache", key)
    os.makedirs(cache, exist_ok=True)
    sdir = os.path.join(rec["dir"], re.sub(r"[^A-Za-z0-9_.-]+", "_", step_name)[:60] + "_" + key[:8])
    os.makedirs(sdir, exist_ok=True)
    open(os.path.join(sdir, "problem.txt"), "w").write(problem_txt)
    print(f"  agent solver: record {rec['dir']} step dir {sdir}", flush=True)
    rounds = int(_env("XPURT_AGENT_ROUNDS", "6"))
    patience = int(_env("XPURT_AGENT_PATIENCE", "2"))
    hist, best, stale = [], None, 0
    improve = _env("XPURT_AGENT_IMPROVE") == "1"
    seed_txt = ""
    if improve:
        key += "-imp"                                           # own cache: improvement-loop responses differ
        if _env("XPURT_AGENT_SEED_TABLE"):
            sr = seed_reference(P, _env("XPURT_AGENT_SEED_TABLE"))
            if sr:
                seed_txt = sr[4]
                print(f"  agent: improvement loop, reference A {sr[3]:.2f} ms ({'feasible' if sr[2]['ok'] else 'infeasible'})", flush=True)
        cache = os.path.join(_runs_dir(), "cache", key)
        os.makedirs(cache, exist_ok=True)
    srec = {"step": step_name, "key": key, "dir": sdir, "rounds": [], "status": "no table", "improve": improve}
    t0 = time.time()
    previous = rec.get("previous_step")
    step_usd = float(_env("XPURT_AGENT_STEP_USD", "inf"))
    for rnd in range(rounds):
        spent = sum(r.get("cost_usd") or 0 for r in srec["rounds"])
        if spent >= step_usd:
            srec["status"] = "step budget" if best is None or not best["chk"]["ok"] else srec["status"]
            print(f"  agent: step budget ${step_usd:g} used (${spent:.2f})", flush=True)
            break
        htxt = _history_text(hist, best)
        if improve:
            goal = ("OBJECTIVE (improvement mode): first a checker-FEASIBLE table, then the smallest outer-chain makespan A "
                    "(the end of the one-shot outer chain in the hyperperiod). Every round is scored; keep proposing "
                    "changes that lower A while staying feasible."
                    + (f" Best feasible A so far: {best['A']:.2f} ms (round {best['round']})." if best is not None and best["chk"]["ok"] else ""))
            htxt = "\n\n".join(x for x in (goal, seed_txt, htxt) if x)
        prompt = _prompt(problem_txt, htxt, previous)
        open(os.path.join(sdir, f"round{rnd}.prompt.md"), "w").write(prompt)
        cf = os.path.join(cache, f"round{rnd}.json")
        cached = None
        if os.path.exists(cf) and not _env("XPURT_AGENT_NO_CACHE"):
            cached = json.load(open(cf))
        rr = {"round": rnd}
        if cached:
            text = cached["text"]
            rr.update(cached=True, cost_usd=0.0, model_id=cached.get("model_id"))
        else:
            from claude_code_client import BudgetExceeded
            cl = _client()
            try:
                res = cl.converse(prompt, system=_SYSTEM, phase=f"{step_name} r{rnd}", parent_call_id=key)
            except BudgetExceeded as e:
                srec["status"] = "budget"
                print(f"  agent: budget exhausted ({e})", flush=True)
                break
            except RuntimeError as e:
                print(f"  agent: call failed ({e})", flush=True)
                rr["error"] = str(e)[:300]
                srec["rounds"].append(rr)
                break
            text = res.text
            json.dump({"text": text, "model_id": res.model_id, "cost_usd": res.cost_usd,
                       "input_tokens": res.input_tokens, "output_tokens": res.output_tokens,
                       "cache_read_input_tokens": res.cache_read_input_tokens,
                       "cache_write_input_tokens": res.cache_write_input_tokens}, open(cf, "w"))
            rr.update(cached=False, cost_usd=res.cost_usd, model_id=res.model_id, input_tokens=res.input_tokens,
                      output_tokens=res.output_tokens, cache_read=res.cache_read_input_tokens,
                      cache_write=res.cache_write_input_tokens, call_s=round((res.duration_ms or 0) / 1e3, 1))
        open(os.path.join(sdir, f"round{rnd}.response.md"), "w").write(text)
        try:
            prop = parse_proposal(text)
        except ValueError as e:
            fb = f"ROUND {rnd}: your reply had no parseable JSON object ({e}). Reply with exactly one ```json block."
            hist.append({"round": rnd, "proposal": {}, "feedback": fb, "score": float("inf"), "note": "no JSON"})
            rr["status"] = "no json"
            srec["rounds"].append(rr)
            continue
        if prop.get("give_up"):
            rr["status"] = "give_up"
            rr["reason"] = str(prop.get("reason", ""))[:400]
            srec["rounds"].append(rr)
            srec["status"] = "give_up" if best is None else srec["status"]
            print(f"  agent r{rnd}: give_up ({rr['reason'][:160]})", flush=True)
            break
        allowed, window, errs, warns = validate(P, prop)
        sub = chk = gtxt = None
        if not errs:
            ts = time.time()
            try:
                sub = subsolve(P, allowed, window)
            except Exception as e:
                errs = [f"subsolve error: {e}"[:300]]
            rr["sub_s"] = round(time.time() - ts, 1)
            if sub and sub.get("start") is not None:
                t = np.asarray(sub["start"], dtype=float) / SCALE
                chk = check(P, t, sub["combo"])
                gtxt = gantt_text(P, t, sub["combo"])
            elif sub:
                errs = [f"subsolve {sub['status']}: no schedule (e.g. your windows leave no room)"]
        fb = feedback(P, rnd, prop, errs, warns, sub, chk, gtxt)
        A_r = outer_A(P, np.asarray(sub["start"], dtype=float) / SCALE, sub["combo"]) if chk else None
        if improve and chk:
            fb = fb.replace("\n", f"\nOUTER-CHAIN MAKESPAN A = {A_r:.2f} ms\n", 1) if "\n" in fb else fb + f"\nOUTER-CHAIN MAKESPAN A = {A_r:.2f} ms"
        open(os.path.join(sdir, f"round{rnd}.feedback.md"), "w").write(fb)
        score = chk["score"] if chk else float("inf")
        h = {"round": rnd, "proposal": prop, "feedback": fb, "score": score, "note": str(prop.get("notes", ""))}
        hist.append(h)
        rr.update(status=("feasible" if chk and chk["ok"] else "infeasible" if chk else "invalid"), score=score,
                  late_ms=chk["late_ms"] if chk else None, max_util=chk["max_util"] if chk else None,
                  n_late=len(chk["late"]) if chk else None, planned_misses=chk["planned_misses"] if chk else None)
        srec["rounds"].append(rr)
        rr["A_ms"] = round(A_r, 4) if A_r is not None else None
        print(f"  agent r{rnd}: {rr['status']} score={score:.1f} " + (f"max_util={chk['max_util']:.3f}" if chk else
                                                                       "; ".join(errs)[:200])
              + (f" A={A_r:.2f}" if A_r is not None else ""), flush=True)
        if improve:
            # feasible beats infeasible; among feasible, smaller A (> 0.05 % better); among infeasible, smaller score
            def _key(sc, ok, A):
                return (0, A) if ok else (1, sc)
            if chk is not None and (best is None or (_key(score, chk["ok"], A_r) < _key(best["score"], best["chk"]["ok"], best["A"])
                                                     and not (chk["ok"] and best["chk"]["ok"] and A_r > best["A"] * (1 - 5e-4)))):
                best = dict(h, t=np.asarray(sub["start"], dtype=float) / SCALE, combo=list(sub["combo"]), chk=chk, A=A_r)
                stale = 0
            else:
                stale += 1
            if best is not None and best["chk"]["ok"]:
                srec["status"] = "feasible"
            if stale >= patience and best is not None and best["chk"]["ok"]:
                srec["status"] = "feasible, no further improvement"
                break
            continue
        improved = chk is not None and (best is None or (score, chk["max_util"]) < (best["score"], best["chk"]["max_util"]))
        if improved:
            best = dict(h, t=np.asarray(sub["start"], dtype=float) / SCALE, combo=list(sub["combo"]), chk=chk, A=A_r)
            stale = 0
        else:
            stale += 1
        if best is not None and best["chk"]["ok"]:
            srec["status"] = "feasible"
            break
        if stale >= patience and best is not None:
            srec["status"] = "no improvement"
            break
    srec["wall_s"] = round(time.time() - t0, 1)
    srec["cost_usd"] = round(sum(r.get("cost_usd") or 0 for r in srec["rounds"]), 4)
    srec["tokens"] = {k: sum(r.get(k) or 0 for r in srec["rounds"])
                      for k in ("input_tokens", "output_tokens", "cache_read", "cache_write")}
    if best is not None:
        srec.update(best_round=best["round"], best_score=best["score"], feasible=bool(best["chk"]["ok"]), best_A=best.get("A"),
                    max_util=best["chk"]["max_util"], planned_misses=best["chk"]["planned_misses"],
                    n_dispatches=best["chk"]["n_dispatches"])
        if srec["status"] == "no table":
            srec["status"] = "best infeasible"
        json.dump({"op": [o.operation_name for o in P.ctx.ops], "team": [P.teams[k] for k in best["combo"]],
                   "start_ms": [round(float(x), 4) for x in best["t"]], "proposal": best["proposal"]},
                  open(os.path.join(sdir, "best_hint.json"), "w"))
        json.dump({"dispatches": dispatches(P, best["t"], best["combo"])}, open(os.path.join(sdir, "best_table.json"), "w"))
    rec["previous_step"] = (f"previous ladder step '{step_name}': {srec['status']}"
                            + (f", best score {best['score']:.1f}; its best proposal: "
                               f"{json.dumps(best['proposal'], separators=(',', ':'))}" if best is not None else ""))
    _record(**srec)
    return best


def _step_name(spec, spec_path):
    b = os.path.splitext(os.path.basename(spec_path))[0]
    return b


def make_solver(kind, spec, spec_path, cpsat_time_limit=None, restrict_to_nonperiodic=True, cpsat_fn=None,
                fallback_fn=None):
    """the `_greedy_fn(workload) -> (t, alpha)` of run_xpurt_schedule for candidate `agent` / `agent+cpsat`.
    cpsat_fn: cpsat_schedule partial (accepts warm_start); fallback_fn: the regular path when the agent finds nothing
    feasible (agent+cpsat: the `cpsat` candidate's own function; agent: greedy)."""
    def _fn(workload):
        P = Problem(workload, spec)
        P.restrict_to_nonperiodic = bool(restrict_to_nonperiodic)     # x's makespan definition for the subsolves
        name = _step_name(spec, spec_path)
        print(f"  agent solver: {name}: {P.ctx.n} ops, {len(P.jobs)} jobs, {len(P.teams)} teams", flush=True)
        best = agent_solve(P, name)
        if best is not None and best["chk"]["ok"]:
            t, alpha = to_t_alpha(P, np.asarray(best["t"]) * SCALE, best["combo"])
            if kind == "agent+cpsat" and cpsat_fn is not None:
                ts = time.time()
                try:
                    t2, a2 = cpsat_fn(workload, warm_start=(t, alpha))
                    c2 = check(P, t2, list(np.argmax(a2, axis=1)))
                    _record()["steps"][-1].update(final_cpsat={"ok": c2["ok"], "max_util": c2["max_util"],
                                                               "wall_s": round(time.time() - ts, 1)})
                    _record()
                    if c2["ok"]:
                        print(f"  agent+cpsat: CP-SAT from the agent hint: ok, max util {c2['max_util']:.3f}", flush=True)
                        return t2, a2
                    print("  agent+cpsat: CP-SAT result fails the checker; keeping the agent table", flush=True)
                except Exception as e:
                    print(f"  agent+cpsat: CP-SAT from the hint failed ({e}); keeping the agent table", flush=True)
            return t, alpha
        if fallback_fn is not None:
            print("  agent solver: no feasible agent table at this step; regular path", flush=True)
            return fallback_fn(workload)
        if best is not None:
            return to_t_alpha(P, np.asarray(best["t"]) * SCALE, best["combo"])
        from greedy_scheduler import greedy_schedule
        return greedy_schedule(workload)
    return _fn
