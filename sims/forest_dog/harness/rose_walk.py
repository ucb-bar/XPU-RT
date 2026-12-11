"""rose_walk: rose-lite schedule walk for closed-loop replays of planned XPU-RT mode tables (case-k1 K1-A9i; shared with netfid).

Semantics are those of Dima's forest-trail replay (XPU-RT sims/scripts/utils/schedule_dispatch.py, commit 3ab117dd, dropped from
the clean tree in 4716526c): a job = all dispatches sharing one job_name, interval = (min start, max end); the job samples its
inputs at its start and its output becomes available at its end (did_model_complete: an end in (t - dt, t]); stale outputs are
used until then. Extended here to
  * two clocks per board mode: the periodic background (student / MPC / map / VAD instances over the table hyperperiod
    table_H_ms) and the navigation epoch (epoch_ms: A for the aperiodic b2b chain of E / G, A_eff for the t9c V / X chains +
    support job), each repeating back to back from the mode entry;
  * dependent navigation chains (job "chain" index) and per-role jobs (depth / seg / post / planner / yolo / support);
  * mode switches: a new walk is anchored at the switch; instances started before it keep their planned end.
Pure Python (no torch / Isaac), importable before the simulation starts.

Walk data per mode (k1-optab sched_t9 "walk" key):
  {"epoch_ms": E, "table_H_ms": H, "jobs": [{"role": depth|seg|post|planner|yolo|student|mpc|support|map|vad, "model", "job",
   "chain", "start_ms", "end_ms", "inst", "period_ms", "epoch_job", ...}]}
A job with period_ms runs on the background clock (period H); every other job (chain jobs, the epoch support job, the aperiodic
navigation chain) on the navigation clock (period E). jobs_from_spec() builds the same list from a scheduled_spec file.
"""
from __future__ import annotations

import json
import math
import re
from collections import defaultdict


# ---- ported from schedule_dispatch.py (3ab117dd): per-job (min start, max end) and the completion test --------------------------
def load_schedule_jobs(spec: dict, time_unit: str = "ms") -> tuple[float, dict[str, tuple[float, float]]]:
    """(period, {job_name: (start, end)}) of a scheduled_spec dict, in the file's unit (schedule_dispatch.load_schedule_jobs
    without the trailing-digit model normalisation, which would merge chain instances)."""
    bounds: dict[str, tuple[float, float]] = {}
    for d in spec["dispatches"].values():
        j = d.get("job_name")
        if j is None:
            continue
        s = float(d["start_time"]); e = s + float(d["duration"])
        bounds[j] = (min(bounds[j][0], s), max(bounds[j][1], e)) if j in bounds else (s, e)
    max_end = max((e for _, e in bounds.values()), default=0.0)
    meta = spec.get("metadata") or {}
    period = max(float(meta.get("makespan", max_end)), max_end)
    return period, bounds


def did_model_complete(intervals, t_in_period: float, control_dt: float) -> bool:
    """schedule_dispatch.did_model_complete: an interval ended in (t - dt, t]."""
    lo = t_in_period - control_dt
    return any(lo < e <= t_in_period for _, e in intervals)


ROLE = [(r"^(fd128|da2|dav2|depth)", "depth"), (r"^(segS|seg|lraspp|clipseg)", "seg"), (r"^dpost", "post"),
        (r"^(vipl|geo|plan)", "planner"), (r"^yolo", "yolo"), (r"^stu", "student"), (r"^(mpc|gmpc)", "mpc"),
        (r"^sup", "support"), (r"^map", "map"), (r"^vad", "vad")]


def role_of(job: str) -> str:
    for pat, r in ROLE:
        if re.match(pat, job):
            return r
    return "other"


def jobs_from_spec(spec: dict, epoch_ms: float, table_H_ms: float = 1000.0) -> dict:
    """Walk data from an accepted scheduled_spec (fallback when the sched file has no "walk" key). Periodic background jobs
    (metadata.periodic_networks: name -> period) get period_ms; chain jobs '<net>__c<k>' get chain k; 'sup' is the epoch job."""
    _, B = load_schedule_jobs(spec)
    per = (spec.get("metadata") or {}).get("periodic_networks") or {}
    J = []
    for job, (s, e) in sorted(B.items(), key=lambda x: x[1][0]):
        m = re.search(r"__c(\d+)$", job); base = re.sub(r"__c\d+$", "", job)
        pm = next((p for n, p in per.items() if re.fullmatch(re.escape(n) + r"\d+", job)), None)
        J.append(dict(role=role_of(job), job=job, model=base, chain=int(m.group(1)) if m else None, start_ms=s, end_ms=e,
                      period_ms=pm, inst=int(job[len(next(n for n in per if job.startswith(n))):]) if pm else None,
                      epoch_job=job == "sup"))
    return dict(epoch_ms=float(epoch_ms), table_H_ms=float(table_H_ms), jobs=J)


# ---- the walk -----------------------------------------------------------------------------------------------------------------
class RoseWalk:
    """events(t_a, t_b) -> sorted [(time_s, 'start'|'end', role, job, inst, chain)] in (t_a, t_b]; a job's end is reported only
    if its start was reported by this walker (or before a switch: in-flight instances keep their planned end)."""

    def __init__(self, mode_walk: dict, t0: float):
        self.inflight = {}                                     # key -> (end_s, role, job, inst, chain)
        self._set(mode_walk, t0)

    def _set(self, w, t0):
        self.w = w; self.t0 = float(t0)
        self.E = float(w["epoch_ms"]) / 1e3; self.H = float(w.get("table_H_ms") or w["epoch_ms"]) / 1e3
        self.J = [(j["role"], j["job"], j.get("inst"), j.get("chain"), float(j["start_ms"]) / 1e3, float(j["end_ms"]) / 1e3,
                   self.H if j.get("period_ms") else self.E) for j in w["jobs"]]

    def switch(self, mode_walk: dict, t: float):
        """new mode table from t (its clocks start at t); in-flight outputs of the old table still land at their end."""
        self._set(mode_walk, t)

    def events(self, ta: float, tb: float):
        ev = []
        for key in list(self.inflight):
            e, r, j, i, c = self.inflight[key]
            if ta < e <= tb + 1e-12:
                ev.append((e, "end", r, j, i, c)); del self.inflight[key]
        for r, j, i, c, s, e, P in self.J:
            k0 = max(0, math.floor((ta - self.t0 - s) / P))
            for k in range(k0, k0 + int((tb - ta) / P) + 2):
                ts = self.t0 + k * P + s
                if ts > tb + 1e-12:
                    break
                if ts > ta + 1e-12:                            # call the first window as (t0 - eps, ...] to include t0
                    key = (j, k, self.t0); te = self.t0 + k * P + e
                    ev.append((ts, "start", r, j, i, c))
                    if te <= tb + 1e-12:
                        ev.append((te, "end", r, j, i, c))
                    else:
                        self.inflight[key] = (te, r, j, i, c)
        ev.sort(key=lambda x: (x[0], x[1] == "start"))
        return ev


if __name__ == "__main__":                                    # print one epoch of a sched mode's walk
    import sys
    J = json.load(open(sys.argv[1])); m = sys.argv[2]
    w = J["modes"][m]["walk"]
    W = RoseWalk(w, 0.0); t = -1e-9
    while t < float(w["epoch_ms"]) / 1e3:
        for x in W.events(t, t + 0.005):
            print(f"{x[0] * 1e3:8.1f} {x[1]:5s} {x[2]:8s} {x[3]}")
        t += 0.005
