#!/usr/bin/env python3
"""Table tools of the XPU-RT canonical walker (runtime/walker).

The text format is MMTABLE 1/2/3 (DESIGN.md "Table format"; the mm format of ModelBlaster's plan interpreter).
Python API (a superset of the table half of ModelBlaster interp/mm_tools.py, same names and behaviour):
  Entry, order_entries, write_table, read_table, trace_rows, check_trace
CLI:
  xw_table.py check T.txt                       parse + structural checks (ids, preds, lists, lanes, impl)
  xw_table.py to-c T.txt --name NAME --out T.h  the table as a const C array (xw_table_desc NAME) for unhosted builds
  xw_table.py order T.txt TRACE.csv             every (entry, epoch) ran after its predecessors; prints violations
  xw_table.py gates T.txt TRACE.csv             release gate check: every root entry started at or after its gate
"""
import argparse
import collections
import csv
import heapq
import sys

MAXH, NCPUH, LANE_FILE0, MAXPRED = 24, 16, 32, 6


class Entry:
    __slots__ = ("id", "node", "inst", "group", "job", "u0", "u1", "start", "dur", "rem", "rel", "dl", "root",
                 "cpus", "preds", "key", "lane", "impl")

    def __init__(self, **kw):
        for k in self.__slots__:
            setattr(self, k, kw.get(k))
        if self.preds is None:
            self.preds = []
        if self.impl is None:
            self.impl = 0


def order_entries(ents):
    """Global order key: virtual start = max(table start, predicted end of same-epoch predecessors), then a
    topological index. Every same-epoch edge goes from a smaller to a strictly larger key (the deadlock-freedom
    argument of the static walker: DESIGN.md "Order")."""
    byid = {e.id: e for e in ents}
    indeg = {e.id: 0 for e in ents}
    succ = collections.defaultdict(list)
    for e in ents:
        for p, eoff in e.preds:
            if eoff == 0:
                indeg[e.id] += 1
                succ[p].append(e.id)
    ready = [(byid[i].start, i) for i, d in indeg.items() if d == 0]
    heapq.heapify(ready)
    vstart, topo = {}, 0
    while ready:
        _, i = heapq.heappop(ready)
        e = byid[i]
        vs = e.start
        for p, eoff in e.preds:
            if eoff == 0:
                vs = max(vs, vstart[p] + byid[p].dur)
        vstart[i] = vs
        e.key = (vs, topo)
        topo += 1
        for s in succ[i]:
            indeg[s] -= 1
            if indeg[s] == 0:
                heapq.heappush(ready, (byid[s].start, s))
    if topo != len(ents):
        raise SystemExit("table has a same-epoch dependency cycle")
    for e in ents:
        for p, eoff in e.preds:
            if eoff == 0 and not byid[p].key < e.key:
                raise SystemExit(f"order key violates edge {p}->{e.id}")


def write_table(path, hyper_ms, epochs, warm, dur_s, nodes, njobs, ents, comment="", lanes=None, dc_nodes=None,
                version=None, order="key"):
    """nodes: list of (name, model, period_ms, deadline_ms); ents: Entry list with ids 0..M-1.
    lanes: {node: boost}: MMTABLE >= 2, those nodes' entries (width 1, CPU harts) go to the lane list 32 + cpu.
    dc_nodes: nodes whose entries get IMPL 1 (plan interpreter A43a dc copy; A100 harts only). Any entry with impl != 0 makes the
    table MMTABLE 3. version forces a version (>= the needed one).
    order: "key" = lists in order_entries order (virtual start, then topological); "id" = lists in entry id order, for
    tables whose ids already are a dependency-respecting global order (ModelBlaster's ingest: topological sort keyed by
    start time); every same-epoch edge must then point to a smaller id."""
    if order == "id":
        for e in ents:
            for p, eoff in e.preds:
                if eoff == 0 and not p < e.id:
                    raise SystemExit(f"order id: edge {p}->{e.id} points forward")
            e.key = (e.id,)
    else:
        order_entries(ents)
    lanes = lanes or {}
    dc_nodes = set(dc_nodes or ())
    for e in ents:
        if e.node in dc_nodes:
            assert min(e.cpus) >= 8, f"dc node {e.node} entry {e.id} on the X100 (A43a: dc models are pinned to the A100)"
            e.impl = 1
    need = 3 if any(e.impl for e in ents) else (2 if lanes else 1)
    ver = max(need, version or 1)
    lists = collections.defaultdict(list)
    for e in sorted(ents, key=lambda x: x.key):
        if e.node in lanes:
            assert len(e.cpus) == 1, f"lane entry {e.id} of {e.node} has width {len(e.cpus)} (S8c: single hart)"
            assert e.cpus[0] < NCPUH, f"lane entry {e.id} of {e.node} on proxy hart {e.cpus[0]} (lanes: CPU harts only)"
            lists[LANE_FILE0 + e.cpus[0]].append(e.id)
            continue
        for c in e.cpus:
            lists[c].append(e.id)
    nidx = {n[0]: i for i, n in enumerate(nodes)}
    with open(path, "w") as f:
        f.write(f"MMTABLE {ver}\n")
        for line in comment.splitlines():
            f.write(f"# {line}\n")
        f.write(f"hyper_ms {hyper_ms:.6f} epochs {epochs} warm {warm} dur_s {dur_s:.3f}\n")
        f.write(f"nodes {len(nodes)}\n")
        for n in nodes:
            f.write(f"node {n[0]} {n[1]} {n[2]:.6f} {n[3]:.6f}" + (f" {int(lanes.get(n[0], 0))}" if ver >= 2 else "") + "\n")
        f.write(f"jobs {njobs} entries {len(ents)}\n")
        for e in ents:
            preds = " ".join(f"{p} {o}" for p, o in e.preds)
            f.write(f"e {e.id} {nidx[e.node]} {e.inst} {e.group} {e.job} {e.u0} {e.u1} {e.start:.6f} {e.dur:.6f} "
                    f"{e.rem:.6f} {e.rel:.6f} {e.dl:.6f} {int(e.root)} {len(e.cpus)} {' '.join(map(str, e.cpus))} "
                    f"{len(e.preds)} {preds}" + (f" {int(e.impl)}" if ver >= 3 else "") + "\n")
        f.write(f"lists {len(lists)}\n")
        for h in sorted(lists):
            f.write(f"l {h} {len(lists[h])} {' '.join(map(str, lists[h]))}\n")


def read_table(path):
    T = {"nodes": [], "ents": [], "lists": []}
    toks = []
    with open(path) as f:
        for line in f:
            if line.startswith("#"):
                continue
            toks += line.split()
    it = iter(toks)
    nx = lambda: next(it)
    assert nx() == "MMTABLE"
    ver = int(nx())
    assert ver in (1, 2, 3), ver
    T["version"] = ver
    nx(); T["hyper_ms"] = float(nx()); nx(); T["epochs"] = int(nx()); nx(); T["warm"] = int(nx()); nx()
    T["dur_s"] = float(nx())
    nx(); nn = int(nx())
    for _ in range(nn):
        nx()
        n = {"name": nx(), "model": nx(), "period_ms": float(nx()), "deadline_ms": float(nx())}
        n["lane"] = int(nx()) if ver >= 2 else 0
        T["nodes"].append(n)
    nx(); T["jobs"] = int(nx()); nx(); ne = int(nx())
    for _ in range(ne):
        nx()
        e = {"id": int(nx()), "node": int(nx()), "inst": int(nx()), "group": int(nx()), "job": int(nx()),
             "u0": int(nx()), "u1": int(nx()), "start": float(nx()), "dur": float(nx()), "rem": float(nx()),
             "rel": float(nx()), "dl": float(nx()), "root": int(nx())}
        nc = int(nx())
        e["cpus"] = [int(nx()) for _ in range(nc)]
        npr = int(nx())
        e["preds"] = [(int(nx()), int(nx())) for _ in range(npr)]
        e["impl"] = int(nx()) if ver >= 3 else 0
        T["ents"].append(e)
    nx(); nl = int(nx())
    for _ in range(nl):
        nx()
        lab, n = int(nx()), int(nx())
        T["lists"].append((lab, [int(nx()) for _ in range(n)]))
    return T


def check(T):
    """structural checks (the model-independent half of xw_table_bind)"""
    errs = []
    ne = len(T["ents"])
    for i, e in enumerate(T["ents"]):
        if e["id"] != i:
            errs.append(f"entry {i}: id {e['id']}")
        if not 1 <= len(e["cpus"]) <= MAXH or any(not 0 <= c < MAXH for c in e["cpus"]):
            errs.append(f"entry {i}: cpus {e['cpus']}")
        if len(e["preds"]) > MAXPRED or any(not 0 <= p < ne or o < 0 for p, o in e["preds"]):
            errs.append(f"entry {i}: preds {e['preds']}")
        if e["impl"] and T["version"] < 3:
            errs.append(f"entry {i}: impl in a version {T['version']} table")
    seen = set()
    for lab, ids in T["lists"]:
        lane = lab >= LANE_FILE0 or (T["version"] >= 2 and 16 <= lab < 32 and ids and T["nodes"][T["ents"][ids[0]]["node"]]["lane"])
        h = lab - LANE_FILE0 if lab >= LANE_FILE0 else (lab - 16 if lane else lab)
        slot = (MAXH + h) if lane else h
        if slot in seen:
            errs.append(f"two lists for walker slot {slot}")
        seen.add(slot)
        for k in ids:
            e = T["ents"][k]
            if h not in e["cpus"]:
                errs.append(f"list {lab}: hart {h} not in entry {k}")
            if lane and (len(e["cpus"]) != 1 or not T["nodes"][e["node"]]["lane"]):
                errs.append(f"list {lab}: lane list entry {k}")
    return errs


def to_c(T, name, src="table"):
    """the table as C: const xw_node_desc / xw_entry_desc / list arrays and one const xw_table_desc NAME"""
    out = [f"/* generated by runtime/walker/tools/xw_table.py to-c from {src}; do not edit */", '#include "xw.h"', ""]
    out.append(f"static const xw_node_desc {name}_nodes[] = {{")
    for n in T["nodes"]:
        out.append(f'    {{"{n["name"]}", "{n["model"]}", {n["period_ms"]!r}, {n["deadline_ms"]!r}, {n["lane"]}}},')
    out.append("};")
    out.append(f"static const xw_entry_desc {name}_ents[] = {{")
    for e in T["ents"]:
        cp = ", ".join(map(str, e["cpus"]))
        pr = ", ".join(str(p) for p, _ in e["preds"]) or "0"
        eo = ", ".join(str(o) for _, o in e["preds"]) or "0"
        out.append(f"    {{.id = {e['id']}, .node = {e['node']}, .inst = {e['inst']}, .group = {e['group']}, "
                   f".job = {e['job']}, .u0 = {e['u0']}, .u1 = {e['u1']}, .start_ms = {e['start']!r}, "
                   f".dur_ms = {e['dur']!r}, .rem_ms = {e['rem']!r}, .rel_ms = {e['rel']!r}, .dl_ms = {e['dl']!r}, "
                   f".root = {e['root']}, .ncpu = {len(e['cpus'])}, .npred = {len(e['preds'])}, .impl = {e['impl']}, "
                   f".cpus = {{{cp}}}, .pred = {{{pr}}}, .eoff = {{{eo}}}}},")
    out.append("};")
    for i, (lab, ids) in enumerate(T["lists"]):
        out.append(f"static const int32_t {name}_l{i}[] = {{{', '.join(map(str, ids)) or '0'}}};")
    out.append(f"static const xw_list_desc {name}_lists[] = {{")
    for i, (lab, ids) in enumerate(T["lists"]):
        out.append(f"    {{{lab}, {len(ids)}, {name}_l{i}}},")
    out.append("};")
    out.append(f"const xw_table_desc {name} = {{")
    out.append(f'    .path = "{name}", .version = {T["version"]}, .hyper_ms = {T["hyper_ms"]!r}, .dur_s = {T["dur_s"]!r},')
    out.append(f'    .epochs = {T["epochs"]}, .warm = {T["warm"]}, .nnodes = {len(T["nodes"])}, .njobs = {T["jobs"]},')
    out.append(f'    .nent = {len(T["ents"])}, .nlists = {len(T["lists"])}, .nodes = {name}_nodes, .ent = {name}_ents,')
    out.append(f"    .lists = {name}_lists,")
    out.append("};")
    return "\n".join(out) + "\n"


def trace_rows(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def check_trace(T, rows, expect_all=True, tol_ns=0):
    """(order violations + missing records, number of records): every (entry, epoch) record starts at or after the
    end of each predecessor's record of the epoch it waits for"""
    ends = {(int(r["entry"]), int(r["epoch"])): (int(r["start_ns"]), int(r["end_ns"]), int(r["status"])) for r in rows}
    bad = 0
    for e in T["ents"]:
        for ep in range(T["epochs"]):
            if (e["id"], ep) not in ends:
                bad += expect_all
                continue
            s = ends[(e["id"], ep)][0]
            for p, eoff in e["preds"]:
                pe = ep - eoff
                if pe >= 0 and ((p, pe) not in ends or ends[(p, pe)][1] > s + tol_ns):
                    bad += 1
    return bad, len(rows)


def gate_lags(T, rows):
    """start - gate (ns) of every run root record, gated tables only; negative = released early (a bug)"""
    H = int(T["hyper_ms"] * 1e6)
    out = []
    if H <= 0:
        return out
    for r in rows:
        e = T["ents"][int(r["entry"])]
        if e["root"] and int(r["status"]) == 0:
            gate = int(r["t0_ns"]) + int(r["epoch"]) * H + int(e["start"] * 1e6)
            out.append(int(r["start_ns"]) - gate)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    a = sp.add_parser("check"); a.add_argument("table")
    a = sp.add_parser("to-c"); a.add_argument("table"); a.add_argument("--name", required=True); a.add_argument("--out", required=True)
    a = sp.add_parser("order"); a.add_argument("table"); a.add_argument("trace")
    a = sp.add_parser("gates"); a.add_argument("table"); a.add_argument("trace")
    A = ap.parse_args()
    T = read_table(A.table)
    if A.cmd == "check":
        errs = check(T)
        print("\n".join(errs) if errs else f"OK version={T['version']} entries={len(T['ents'])} lists={len(T['lists'])}")
        sys.exit(1 if errs else 0)
    if A.cmd == "to-c":
        errs = check(T)
        if errs:
            raise SystemExit("\n".join(errs))
        open(A.out, "w").write(to_c(T, A.name, A.table))
    elif A.cmd == "order":
        bad, n = check_trace(T, trace_rows(A.trace))
        print(f"records={n} order_violations_or_missing={bad}")
        sys.exit(1 if bad else 0)
    elif A.cmd == "gates":
        lags = sorted(gate_lags(T, trace_rows(A.trace)))
        if not lags:
            print("no gated roots"); return
        print(f"roots={len(lags)} early={sum(l < 0 for l in lags)} min_ns={lags[0]} median_ns={lags[len(lags) // 2]} "
              f"p99_ns={lags[int(0.99 * (len(lags) - 1))]} max_ns={lags[-1]}")
        sys.exit(1 if lags[0] < 0 else 0)


if __name__ == "__main__":
    main()
