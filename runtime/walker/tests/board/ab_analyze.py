#!/usr/bin/env python3
"""Board A/B of the canonical walker against a legacy walker on the same table.

  ab_analyze.py TABLE.txt RUN... [--warm W] [--json OUT]
RUN = LABEL:KIND:PATH, KIND = csv (canonical or legacy interpreter walker trace: OUT.<i>.csv) or k1log (the K1 static
walker's stdout: MODELBLASTER_XPURT_TRACE, ticks relative to run_t0, `ticks_per_sec=`).
Per run: records, missing, order violations (an entry started before a predecessor of the epoch it waits for ended),
early releases (a gated entry started before t0 + epoch H + start_ms), per measured epoch (epoch >= W) the makespan
(last end - epoch start) and the deadline misses (job end > t0 + epoch H + dl_ms), and the per-hart dispatch order
(every master hart's (entry, epoch) sequence by start time; an entry's master is its first table hart, the lowest of a
gang; a master runs its entries in list order, so this order does not depend on timing, run-ahead excepted). Prints one row per
run and whether every run's per-hart order equals the first run's.
"""
import argparse
import collections
import csv
import json
import os
import re
import statistics
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "tools"))
import xw_table as xt  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("table"); ap.add_argument("runs", nargs="+")
ap.add_argument("--warm", type=int, default=None); ap.add_argument("--json")
ap.add_argument("--skip-zero-cost", action="store_true", help="drop the zero-cost entries (dispatch_id -1 in a k1log trace) from every run")
A = ap.parse_args()
T = xt.read_table(A.table)
H = T["hyper_ms"] * 1e6
W = T["warm"] if A.warm is None else A.warm
ents = T["ents"]


def load(kind, path):
    """-> {(entry, epoch): (start_ns, end_ns)}, t0_ns"""
    recs = {}
    if kind == "csv":
        t0 = None
        for r in csv.DictReader(open(path)):
            if int(r["status"]) != 0:
                continue
            recs[(int(r["entry"]), int(r["epoch"]))] = (int(r["start_ns"]), int(r["end_ns"]))
            t0 = int(r["t0_ns"])
        return recs, t0
    txt = open(path, errors="replace").read()
    tps = int(re.search(r"ticks_per_sec=(\d+)", txt).group(1))
    body = txt.split("=== MODELBLASTER_XPURT_TRACE_BEGIN ===")[1].split("=== MODELBLASTER_XPURT_TRACE_END ===")[0]
    for r in csv.DictReader(body.strip().splitlines()):
        if int(r["dispatch_id"]) < 0:
            ZERO.add(int(r["entry_id"]))
        s, e = int(r["actual_start_cycles"]), int(r["actual_end_cycles"])
        if e == 0:
            continue
        # the static walker's single cycle comes after its own warm-up pass: it is compared with the canonical
        # walker's first measured epoch W (t0 shifted back by W hyperperiods)
        recs[(int(r["entry_id"]), W)] = (s * 1e9 / tps + W * H, e * 1e9 / tps + W * H)
    return recs, 0


ZERO = set()
LEGACY_ONE_CYCLE = [False]


def analyze(recs, t0):
    if A.skip_zero_cost:
        recs = {k: v for k, v in recs.items() if k[0] not in ZERO}
    missing = order = early = 0
    first = W if LEGACY_ONE_CYCLE[0] else 0
    for e in ents:
        if A.skip_zero_cost and e["id"] in ZERO:
            continue
        for ep in range(first, W + 1 if LEGACY_ONE_CYCLE[0] else T["epochs"]):
            if (e["id"], ep) not in recs:
                missing += 1
                continue
            s = recs[(e["id"], ep)][0]
            for p, eoff in e["preds"]:
                pe = ep - eoff
                if pe >= 0 and (p, pe) in recs and recs[(p, pe)][1] > s:
                    order += 1
            if e["root"] and H > 0 and s < t0 + ep * H + e["start"] * 1e6:
                early += 1
    spans, misses = [], 0
    jobs = collections.defaultdict(list)
    for e in ents:
        jobs[e["job"]].append(e)
    for ep in range(W, W + 1 if LEGACY_ONE_CYCLE[0] else T["epochs"]):
        base = t0 + ep * H
        ends = [recs[(e["id"], ep)][1] for e in ents if (e["id"], ep) in recs]
        if ends:
            spans.append((max(ends) - base) / 1e6)
        for j, es in jobs.items():
            end = max((recs[(e["id"], ep)][1] for e in es if (e["id"], ep) in recs), default=None)
            if end is not None and end > base + es[0]["dl"] * 1e6:
                misses += 1
    seq = collections.defaultdict(list)
    for (eid, ep), (s, _) in recs.items():
        seq[ents[eid]["cpus"][0]].append((s, eid, ep))     # the entry's master hart (lowest of a gang)
    sig = {h: [(x[1], x[2]) for x in sorted(v)] for h, v in seq.items()}
    return dict(records=len(recs), missing=missing, order_violations=order, early_releases=early,
                makespan_ms=statistics.median(spans) if spans else None,
                makespan_max_ms=max(spans) if spans else None, misses=misses, sig=sig)


rows = []
loaded = []
for spec in A.runs:
    label, kind, path = spec.split(":", 2)
    loaded.append((label, *load(kind, path)))
for (label, recs, t0), spec in zip(loaded, A.runs):
    LEGACY_ONE_CYCLE[0] = spec.split(":", 2)[1] == "k1log"
    r = analyze(recs, t0)
    r["label"] = label
    rows.append(r)
ref = rows[0]["sig"]
for r in rows:
    diff = sum(1 for h in set(ref) | set(r["sig"]) if ref.get(h) != r["sig"].get(h))
    r["order_same_as_first"] = diff == 0
    r["harts_with_other_order"] = diff
    ms = f"{r['makespan_ms']:.3f}" if r["makespan_ms"] is not None else "-"
    mx = f"{r['makespan_max_ms']:.3f}" if r["makespan_max_ms"] is not None else "-"
    print(f"{r['label']:<14} records={r['records']} missing={r['missing']} order_violations={r['order_violations']} "
          f"early={r['early_releases']} makespan_med_ms={ms} makespan_max_ms={mx} misses={r['misses']} "
          f"per_hart_order_same_as_first={r['order_same_as_first']} ({r['harts_with_other_order']} harts differ)")
if A.json:
    json.dump([{k: v for k, v in r.items() if k != "sig"} for r in rows], open(A.json, "w"), indent=1)
