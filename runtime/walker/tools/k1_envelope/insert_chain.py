#!/usr/bin/env python3
"""k1-envelope: the voice-command chain inserted into a solved K1 mode table (the vq-rt-gantt gen_rt.py idea: the
event's jobs go wherever the table's own jobs keep their slots), as a list simulation on the table's busy intervals.

The table (XPU-RT schedule JSON, hyperperiod H) repeats; its dispatches keep their planned harts and times. The chain's
jobs run in order (ASR -> parser calls -> grounding), each non-preemptive on one of its offered (kind, width) options:
it starts at the earliest time >= its predecessor's end at which `width` harts of that kind are all idle for its whole
duration (harts of a team picked among the idle ones). Utilisation of the table is unchanged, so the table's deadlines
hold by construction; the chain's latency is the answer.

  insert_chain.py SCHED.json CHAIN.json [--start-ms 0] [--horizon-s 120]
CHAIN.json: [{"name": "asr", "opts": [["C", 4, ms], ["E", 4, ms], ...]}, ...]  (kinds C = harts 0-3, E = harts 4-7)
"""
import argparse
import json

HARTS = {"C": [0, 1, 2, 3], "E": [4, 5, 6, 7]}


def hart_of(m):
    k, i = m.strip().split("#")
    return (0 if k == "CPU_P" else 4) + int(i)


def busy_intervals(sched):
    H = float(sched["metadata"].get("hyperperiod_ms") or 0) if "metadata" in sched else 0
    b = {h: [] for h in range(8)}
    end = 0.0
    for d in sched["dispatches"].values():
        s, t = float(d["start_time"]), float(d["duration"])
        end = max(end, s + t)
        for m in str(d["hardware_target"]).split("+"):
            b[hart_of(m)].append((s, s + t))
    return b, H, end


def free_at(b, H, h, s, e):
    """hart h idle during [s, e) given the table repeating every H"""
    k0, k1 = int(s // H) - 1, int(e // H) + 1
    for k in range(k0, k1 + 1):
        for (a, z) in b[h]:
            if a + k * H < e and z + k * H > s:
                return False
    return True


def next_edge(b, H, h, t):
    """the next interval end on hart h after t (candidate start times)"""
    best = None
    k0 = int(t // H)
    for k in (k0, k0 + 1):
        for (a, z) in b[h]:
            z2 = z + k * H
            if z2 > t and (best is None or z2 < best):
                best = z2
    return best


def place(b, H, t0, opts, horizon):
    best = None
    for kind, w, ms in opts:
        harts = HARTS[kind]
        t = t0
        while t < horizon:
            idle = [h for h in harts if free_at(b, H, h, t, t + ms)]
            if len(idle) >= w:
                if best is None or t + ms < best[1]:
                    best = (t, t + ms, kind, w, idle[:w])
                break
            cands = [x for x in (next_edge(b, H, h, t) for h in harts) if x is not None and x > t]
            t = min(cands) if cands else t + 1.0
    return best


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("sched")
    ap.add_argument("chain")
    ap.add_argument("--start-ms", type=float, default=0.0)
    ap.add_argument("--horizon-s", type=float, default=300.0)
    ap.add_argument("--hyper-ms", type=float, default=None)
    a = ap.parse_args()
    S = json.load(open(a.sched))
    b, H, end = busy_intervals(S)
    H = a.hyper_ms or H or end
    t = a.start_ms
    out = []
    for job in json.load(open(a.chain)):
        p = place(b, H, t, job["opts"], a.horizon_s * 1000.0)
        if p is None:
            out.append({"name": job["name"], "placed": False})
            print(json.dumps({"chain": out, "latency_ms": None}))
            return
        s, e, kind, w, hs = p
        out.append({"name": job["name"], "start_ms": round(s, 2), "end_ms": round(e, 2), "kind": kind, "width": w,
                    "harts": hs})
        t = e                                   # the chain is sequential: the next job starts after this one ends
    print(json.dumps({"hyperperiod_ms": H, "chain": out, "latency_ms": round(t - a.start_ms, 2)}, indent=1))



if __name__ == "__main__":
    main()
