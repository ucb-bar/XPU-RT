#!/usr/bin/env python3
"""A16 decomposition on K1 with docs/rewrite/xpurt_analysis/scripts/{decomp,handoff}.py (imported, not modified):
plan vs replay vs actual (makespan A and periodic misses) and hand-off latency, static walker vs old dynamic generator.
  decomp_k1.py static|old <cell> ...
static: runs_static/<cell>/cpsat_b*.txt (static walker; trace in rdtime ticks, ticks_per_sec from its stdout)
old:    runs_cpsat/<cell>/cpsat_b*.txt   (old POSIX generator; trace in ns) -- decomp.py's own K1 loader
Prints decomp JSON lines + one handoff summary line per cell."""
import glob, json, os, re, sys, collections
import numpy as np
sys.path.insert(0, "/scratch/dima/riskybot_dissertation/docs/rewrite/xpurt_analysis/scripts")
import decomp
VS = "/scratch2/dima/vsros_sweep"
mode, cells = sys.argv[1], sys.argv[2:]

def load_static(cell):
    spec = json.load(open(f"{VS}/k1/xpurt/data/toplevel/vsros_k1/networks_{cell}.json"))
    decomp.NETS_CACHE.clear(); decomp.NETS_CACHE.update(spec["networks"].keys())
    sched = f"{VS}/k1/bins/{cell}/sched_{cell}_cpsat.json"
    for f in sorted(glob.glob(f"{VS}/k1/runs_static/{cell}/cpsat_b*.txt")):
        txt = open(f, errors="replace").read()
        if "MODELBLASTER_XPURT_TRACE_BEGIN" not in txt:
            continue
        m = re.search(r"ticks_per_sec=(\d+)", txt)
        rows = decomp.parse_trace(txt)
        table, nm, nr = decomp.k1_deps(sched, rows)
        for r in rows:
            e = int(r["entry_id"]); table[e] = (table.get(e, ([], None))[0], [int(r["hart"])])
        yield os.path.relpath(f, VS), rows, table, spec, 1e3 / float(m.group(1) if m else 24e6)

loader = load_static if mode == "static" else (lambda c: decomp.load_runs("k1", c))
for c in cells:
    same, cross = [], []
    for name, rows, table, spec, scale in loader(c):
        r = decomp.analyse(rows, table, spec, scale)
        print(json.dumps(dict(platform="k1", walker=mode, cell=c, run=name, **r)))
        E = {}
        t0 = min(int(x["actual_start_cycles"]) for x in rows if int(x["actual_start_cycles"]) > 0)
        for x in rows:
            e = int(x["entry_id"]); s, en = int(x["actual_start_cycles"]), int(x["actual_end_cycles"])
            if s == 0 and en == 0: continue
            deps, harts = table.get(e, ([], None))
            E[e] = dict(s=(s - t0) * scale, e=(en - t0) * scale, deps=deps, harts=tuple(harts or [int(x["hart"])]))
        prev = {}
        for e in sorted(E):
            x = E[e]; pe = max([prev.get(h, 0.0) for h in x["harts"]])
            ds = [E[d] for d in x["deps"] if d in E]
            if ds:
                b = max(ds, key=lambda d: d["e"])
                if b["e"] >= pe:
                    (same if set(b["harts"]) & set(x["harts"]) else cross).append(1e3 * (x["s"] - b["e"]))
            for h in x["harts"]: prev[h] = max(prev.get(h, 0.0), x["e"])
    f = lambda a: "n=%d med %.1f p90 %.1f us" % (len(a), np.median(a), np.percentile(a, 90)) if a else "n=0"
    print(f"HANDOFF k1 {mode} {c:30s} same-worker {f(same)} | cross-worker {f(cross)}", file=sys.stderr)
