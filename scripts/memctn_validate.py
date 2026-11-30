#!/usr/bin/env python3
"""Check a memctn parameter file against board walker traces: does it predict how much each op slows down?

    memctn_validate.py --params P.json [P2.json ...] --base RUN_DIR [...] --test RUN_DIR [...]

A run directory holds what scripts/k3_walker_feedback/run_schedule_on_k3.sh copies (scheduled_*.json,
*_trace.csv) and, if aggressor threads ran next to the walker (tools/memcontend -X), an aggressors.json:
[{"cpus": [...], "read_gbps": per-thread GB/s, "write_gbps": per-thread GB/s, "l2_resident": bool}]
(l2_resident: the aggressor buffer fits its L2, so it loads memctn's L2 term q instead of DRAM pressure p).

For every dispatch instance the model's slowdown is integrated over the instance's measured interval, from the
dispatches that overlapped it in the trace and the aggressors (memctn's own harmonic time average: duration /
integral dt / s(t)). Prediction and measurement are compared as *changes* between the --base runs and the
--test runs, op by op (same network, IR dispatch and hart): measured = median duration in test / median in base,
predicted = median predicted slowdown in test / median in base. That cancels whatever both runs share (walker
overhead, cache warmth, profile error) and isolates contention. A "no contention model" row (predicted change 1)
is printed for reference.
"""
from __future__ import annotations

import argparse
import bisect
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "xpu-rt"))
import memctn as MC  # noqa: E402
import walker_sim as W  # noqa: E402


def kind_of_cpu(params: dict, cpu: int) -> str:
    best = None
    for t, (base, kind) in params["machines"].items():
        if cpu >= base and (best is None or base > best[0]):
            best = (base, kind)
    return best[1]


def _real_producers(table, tr, idx, memo):
    """Trace entries that produced entry idx's input, looking through zero-cost (view) entries."""
    if idx in memo:
        return memo[idx]
    out = []
    for d in table[idx].deps:
        if table[d].net != table[idx].net or table[d].inst != table[idx].inst:
            continue
        out += _real_producers(table, tr, d, memo) if tr[d]["zero"] else [d]
    memo[idx] = out
    return out


def run_predictions(run: Path, M: MC.MemModel, params: dict, T_iso: dict, producer_aware: bool = True) -> dict:
    """{(net, did, hart): [(measured ms, predicted slowdown)]} for one run."""
    table = W.load_table(next(run.glob("scheduled_*.json")))
    tr = W.read_trace(next(run.glob("*_trace.csv")), table)
    ext = []
    ag = run / "aggressors.json"
    if ag.exists():
        for g in json.loads(ag.read_text()):
            for c in g["cpus"]:
                k = kind_of_cpu(params, c)
                bw = g.get("read_gbps", 0.0) + M.pi_w.get(k, 0.0) * g.get("write_gbps", 0.0)
                if g.get("l2_resident"):        # buffer fits the L2: operand traffic through it, no DRAM
                    ext.append(MC.Demand(p=0.0, mu=0.0, kind=k, clusters=frozenset({M.cluster_of(c)}), q=bw))
                else:
                    ext.append(MC.Demand(p=bw, mu=0.0, kind=k, clusters=frozenset({M.cluster_of(c)}), q=0.0))
    items = []
    for e, t in zip(table, tr):
        if t["zero"] or t["dur"] <= 0:
            continue
        cpu = t["ran_on"]
        kind = kind_of_cpu(params, cpu)
        Ti = T_iso.get((e.net, e.ir_did, kind))
        if Ti is None:
            continue
        d = M.demand(e.net, e.ir_did, kind, (cpu,), Ti)
        items.append((t["s"], t["f"], d, e, cpu))
    if producer_aware and M.producer_aware:
        # Producer-aware reads: an input is local if its producer ran on one of this op's L2 clusters and less
        # than that cluster's L2 share streamed through it between the producer's end and this op's start.
        from memctn_sched import Ledger
        led = Ledger(type("_MC", (), {"model": M})())
        for s0, f0, d0, _e, _c in items:
            led.commit(d0, s0, f0)
        memo: dict = {}
        adj = []
        for s0, f0, d0, e, cpu in items:
            prods = _real_producers(table, tr, e.idx, memo)
            loc = 0.0
            if prods:
                hit = 0
                for p in prods:
                    pc = tr[p]["ran_on"]
                    shared = d0.clusters & frozenset({M.cluster_of(pc)})
                    if not shared:
                        continue
                    cap = M.l2_share * min(M.l2_mb_cluster.get(k, 0.0) for k in shared)
                    if cap > 0 and led.streamed_mb(shared, tr[p]["f"], s0) > cap:
                        continue
                    hit += 1
                loc = hit / len(prods)
            kind = kind_of_cpu(params, cpu)
            d1 = M.demand(e.net, e.ir_did, kind, (cpu,), T_iso[(e.net, e.ir_did, kind)], local=loc) if loc else d0
            adj.append((s0, f0, d1, e, cpu))
        items = adj
    items.sort(key=lambda x: x[0])
    starts = [x[0] for x in items]
    maxlen = max((x[1] - x[0] for x in items), default=0.0)
    out = defaultdict(list)
    for i, (s, f, d, e, cpu) in enumerate(items):
        lo = bisect.bisect_left(starts, s - maxlen)
        hi = bisect.bisect_right(starts, f)
        co = [(max(s, x[0]), min(f, x[1]), x[2]) for x in items[lo:hi] if x is not items[i] and x[1] > s and x[0] < f]
        pts = sorted({s, f} | {a for a, _b, _d in co} | {b for _a, b, _d in co})
        prog = 0.0
        for a, b in zip(pts, pts[1:]):
            mid = 0.5 * (a + b)
            L = sum(M.contrib(d, x) for a2, b2, x in co if a2 <= mid < b2) + sum(M.contrib(d, x) for x in ext)
            prog += (b - a) / M.slowdown_at(d, L)
        out[(e.net, e.ir_did, cpu)].append((f - s, (f - s) / prog if prog > 0 else 1.0))
    return out


def iso_times(spec: dict) -> dict:
    sys.path.insert(0, str(ROOT / "xpu-rt"))
    import memctn_traffic as T
    hw = spec["hardware"]
    target = hw.get("profile", {}).get("target", "board")
    out = {}
    for k, phw in hw["profile_hw"].items():
        for net in spec["networks"]:
            for did, (_op, _sh, t) in T.load_profile_rows(ROOT / hw["profile"]["gen_root"], target, phw, net).items():
                out[(net, did, k.upper())] = t
    return out


def compare(params_path: Path, base: list[Path], test: list[Path], T_iso: dict, producer_aware: bool = True) -> dict:
    params = json.loads(params_path.read_text())
    M = MC.MemModel(params)

    def merged(runs):
        acc = defaultdict(list)
        for r in runs:
            for k, v in run_predictions(r, M, params, T_iso, producer_aware).items():
                acc[k] += v
        return acc
    B, X = merged(base), merged(test)
    rows = []
    for k in X:
        if k in B and len(B[k]) >= 2 and len(X[k]) >= 2:
            meas = statistics.median(m for m, _ in X[k]) / statistics.median(m for m, _ in B[k])
            pred = statistics.median(p for _, p in X[k]) / statistics.median(p for _, p in B[k])
            rows.append((k, meas, pred))
    return {"rows": rows}


def summarize(name: str, rows) -> str:
    if not rows:
        return f"{name}: no ops in common"
    err = [abs(p - m) for _k, m, p in rows]
    bias = statistics.fmean(p - m for _k, m, p in rows)
    meas = [m for _k, m, _p in rows]
    pred = [p for _k, _m, p in rows]
    mx, my = statistics.fmean(meas), statistics.fmean(pred)
    cov = sum((a - mx) * (b - my) for a, b in zip(meas, pred))
    vx = sum((a - mx) ** 2 for a in meas) ** 0.5
    vy = sum((b - my) ** 2 for b in pred) ** 0.5
    r = cov / (vx * vy) if vx > 0 and vy > 0 else float("nan")
    return (f"{name:28s} ops {len(rows):4d}  measured change median {statistics.median(meas):.3f}  predicted "
            f"median {statistics.median(pred):.3f}  MAE {statistics.fmean(err):.3f}  bias {bias:+.3f}  r {r:+.2f}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--spec", required=True, type=Path)
    ap.add_argument("--params", nargs="+", required=True, type=Path)
    ap.add_argument("--base", nargs="+", required=True, type=Path)
    ap.add_argument("--test", nargs="+", required=True, type=Path)
    ap.add_argument("--by-net", action="store_true")
    ap.add_argument("--json", type=Path, help="write per-op rows here")
    a = ap.parse_args()
    T_iso = iso_times(json.loads(a.spec.read_text()))
    dump = {}
    first = None
    for p in a.params:
        res = compare(p, a.base, a.test, T_iso)
        rows = res["rows"]
        first = first or rows
        print(summarize(p.stem[-40:], rows))
        if a.by_net:
            for net in sorted({k[0] for k, _m, _p in rows}):
                print("   " + summarize(net, [r for r in rows if r[0][0] == net]))
        dump[str(p)] = [[list(k), m, pr] for k, m, pr in rows]
    if first:
        print(summarize("no contention model", [(k, m, 1.0) for k, m, _p in first]))
    if a.json:
        a.json.write_text(json.dumps(dump, indent=1) + "\n")


if __name__ == "__main__":
    main()
