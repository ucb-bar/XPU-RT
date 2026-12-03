#!/usr/bin/env python3
"""Canonical-walker tables and model glue for the FireSim / Chipyard Zephyr app (apps/zephyr_codegen) from
ModelBlaster's dispatch table of a schedule (pipeline/ingest_xpurt_schedule.py: <sched>.c / <sched>.h, the table the
generated Zephyr walker of the Fig 5.10 FireSim cells was built from).

  xw_zephyr_ingest.py SCHED.c --name SCHED_NAME --backends gemmini_q31,rvv --gen NET=DIR ... --out-dir OUT
                      [--warm] [--aper NET,...] [--compact auto|0|1] [--check-only]

Writes OUT/xw_main.txt (MMTABLE 3) and, with --warm, OUT/xw_warm.txt; OUT/xwfs_glue.c (the codegen executor's models
over the per-(model, backend) DISPATCH_FNS tables, the trace metadata, outputs / golden check / profile printing) and
OUT/xwfs_cfg.h. The app's CMake compiles each table to C with `xw_table.py to-c`.

Mapping (one canonical entry per scheduled dispatch; ids = the dispatch table's entry ids):
  node = network, job = (network, instance), group = position of the dispatch in its job (table order),
  unit range = [dispatch_id, dispatch_id + 1) of the network's DISPATCH_FNS table; a zero-cost IR op (dispatch_id -1:
  view / chunk, no kernel) runs the no-op unit OP_COUNT (a sync point, as the generated walker posts its semaphore),
  cpus = the dispatch's harts (a composite's `hart` first, so the team master is the hart the generated walker ran it
  on), impl = index of the dispatch's impl in --backends (MMTABLE 3),
  preds = the data deps and the time_dep edge (same epoch),
  root = a dispatch with no data dep inside its own job (a job's graph root; a dep on another job, e.g. a pipeline
  stage's input, does not count): the canonical walker gates roots at t0 + start (the generated walker gated
  dispatch_id 0 only; for the single-root jobs of every Fig 5.10 cell both are the same set),
  lists = hart h's entries in table order (the generated walker's per-(kind, hart) worker order; composites are helper
  items in the other harts' lists at the same position).
One-shot: epochs 1, hyper_ms = the planned makespan (gates on). --warm adds a table of every network's instance-0
entries (data deps only, no gates, not traced), run before the measured table: the generated walker's
MODELBLASTER_XPURT_WARM pre-pass (Q608 option 2).
"""
import argparse
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import xw_table as xt  # noqa: E402

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("sched_c")
ap.add_argument("--name", required=True, help="schedule name (SCHED_NAME of the dispatch table)")
ap.add_argument("--backends", required=True, help="comma list, the order of the impl index")
ap.add_argument("--gen", action="append", default=[], help="NET=DIR: the network's generated/<first backend> dir")
ap.add_argument("--out-dir", required=True)
ap.add_argument("--warm", action="store_true")
ap.add_argument("--aper", default="", help="aperiodic networks (compact trace rows)")
ap.add_argument("--compact", default="auto", help="compact trace: auto (> 5000 entries, as the campaign), 0, 1")
A = ap.parse_args()

src = open(A.sched_c).read()
arrays = {m.group(1): [int(x) for x in m.group(2).replace(" ", "").split(",") if x]
          for m in re.finditer(r"static const int (\w+)\[\] = \{([^}]*)\};", src)}
rows = []
for line in src.splitlines():
    if not line.lstrip().startswith("{ .entry_id"):
        continue
    f = {k: v.strip() for k, v in re.findall(r'\.(\w+) = ("[^"]*"|[^,}]+)', line)}
    s = lambda k: f[k].strip('"')
    deps = arrays[f["deps"]] if f["deps"] != "NULL" else []
    harts = arrays[f["harts"]] if f["harts"] != "NULL" else [int(f["hart"])]
    rows.append(dict(id=int(f["entry_id"]), net=s("network"), inst=int(f["instance"]), did=int(f["dispatch_id"]),
                     kind=s("core_kind"), impl=s("impl"), hart=int(f["hart"]), start=float(f["start_time_ms"].rstrip("f")),
                     dur=float(f["duration_ms"].rstrip("f")), deps=deps, td=int(f["time_dep_entry_id"]), harts=harts))
rows.sort(key=lambda r: r["id"])
assert [r["id"] for r in rows] == list(range(len(rows))), "table ids"
upper = re.search(r"extern const xpurt_sched_entry_t (\w+)_TABLE\[", open(A.sched_c[:-2] + ".h").read()).group(1)
BS = A.backends.split(",")
nets = []
for r in rows:
    if r["net"] not in nets:
        nets.append(r["net"])
gen = dict(kv.split("=", 1) for kv in A.gen)
opc = {}
for n in nets:
    h = open(os.path.join(gen[n], "model.h")).read()
    opc[n] = int(re.search(r"#define MODEL_%s_OP_COUNT\s+(\d+)" % re.escape(n.upper()), h).group(1))
for r in rows:
    assert r["impl"] in BS, f"entry {r['id']}: impl {r['impl']} not in --backends {BS}"
    assert r["hart"] == r["harts"][0], f"entry {r['id']}: hart {r['hart']} is not first of {r['harts']}"
    assert -1 <= r["did"] < opc[r["net"]], f"entry {r['id']}: dispatch {r['did']} of {r['net']} (OP_COUNT {opc[r['net']]})"
    for p in r["deps"] + ([r["td"]] if r["td"] >= 0 else []):
        assert p < r["id"], f"entry {r['id']}: forward edge from {p}"


def reduce_preds(preds, byid, limit=xt.MAXPRED):
    """drop preds implied by another pred (an ancestor of it through same-epoch edges); only when over the limit"""
    if len(preds) <= limit:
        return preds
    keep = []
    for p in preds:
        implied = False
        for q in preds:
            if q == p:
                continue
            stack, seen = [q], set()
            while stack and not implied:
                x = stack.pop()
                for y in byid[x]:
                    if y == p:
                        implied = True
                        break
                    if y not in seen and y >= p:
                        seen.add(y)
                        stack.append(y)
            if implied:
                break
        if not implied:
            keep.append(p)
    assert len(keep) <= limit, f"{len(keep)} irreducible preds"
    return keep


def build(sel, warm):
    """Entry list over the selected rows (re-indexed in table order)."""
    idx = {r["id"]: i for i, r in enumerate(sel)}
    jobs, groups, ents, edges = {}, {}, [], {}
    for r in sel:
        j = jobs.setdefault((r["net"], r["inst"]), len(jobs))
        g = groups.get(j, 0)
        groups[j] = g + 1
        p = [idx[d] for d in r["deps"]]
        if not warm and r["td"] >= 0:
            p.append(idx[r["td"]])
        p = sorted(set(p))
        edges[idx[r["id"]]] = p
        u = r["did"] if r["did"] >= 0 else opc[r["net"]]
        ents.append(xt.Entry(id=idx[r["id"]], node=r["net"], inst=r["inst"], group=g, job=j, u0=u, u1=u + 1,
                             start=r["start"], dur=r["dur"], rem=r["dur"], rel=0.0, dl=0.0,
                             root=int(not warm and not any((rows[d]["net"], rows[d]["inst"]) == (r["net"], r["inst"])
                                                            for d in r["deps"])),
                             cpus=list(r["harts"]), impl=BS.index(r["impl"]),
                             preds=None))
    nred = 0
    for e in ents:
        p = reduce_preds(edges[e.id], edges)
        nred += len(edges[e.id]) - len(p)
        e.preds = [(x, 0) for x in p]
    return ents, len(jobs), nred


os.makedirs(A.out_dir, exist_ok=True)
H = max(r["start"] + r["dur"] for r in rows)
ninst = {n: 1 + max(r["inst"] for r in rows if r["net"] == n) for n in nets}
nodes = [(n, n, H / ninst[n], H / ninst[n]) for n in nets]
ents, njobs, nred = build(rows, warm=False)
for e in ents:
    e.rel = e.dl = 0.0
xt.write_table(os.path.join(A.out_dir, "xw_main.txt"), H, 1, 0, 0.0, nodes, njobs, ents, version=3, order="id",
               comment=f"{A.name}: {os.path.abspath(A.sched_c)} (xw_zephyr_ingest.py), one-shot, roots gated")
stats = dict(entries=len(rows), jobs=njobs, roots=sum(e.root for e in ents),
             did0=sum(r["did"] == 0 for r in rows), zero_cost=sum(r["did"] < 0 for r in rows),
             composites=sum(len(r["harts"]) > 1 for r in rows), preds_reduced=nred,
             roots_not_did0=sum(1 for r, e in zip(rows, ents) if e.root and r["did"] != 0),
             did0_not_root=sum(1 for r, e in zip(rows, ents) if r["did"] == 0 and not e.root))
nwarm = 0
if A.warm:
    sel = [r for r in rows if r["inst"] == 0]
    wents, wjobs, _ = build(sel, warm=True)
    xt.write_table(os.path.join(A.out_dir, "xw_warm.txt"), 0.0, 1, 0, 0.0, nodes, wjobs, wents, version=3, order="id",
                   comment=f"{A.name}: warm pre-pass, instance 0 of every network, data deps only, no gates")
    nwarm = len(wents)
compact = (len(rows) > 5000) if A.compact == "auto" else A.compact == "1"
aper = [a for a in A.aper.split(",") if a and a != "-"]

# ---- glue ------------------------------------------------------------------------------------------------------
L = []
w = L.append
w("/* generated by runtime/walker/tools/xw_zephyr_ingest.py; do not edit */")
w("#include <stdio.h>\n#include <string.h>\n#include <stdint.h>")
w('#include "xw.h"\n#include "xw_exec_codegen.h"\n#include "xwfs.h"')
for n in nets:
    w(f'#include "{n}_model.h"\n#include "{n}_test_io.h"')
w(f'#include "{A.name}.h"')
w("")
for n in nets:
    N = n.upper()
    for b in BS:
        w(f"extern const model_{n}_dispatch_fn MODEL_{N}_DISPATCH_FNS_{b.upper()}[MODEL_{N}_OP_COUNT];")
        w(f"void model_{n}_reset_profile_{b}(void);")
        w(f"const model_{n}_op_record_t *model_{n}_profile_records_{b}(int *count);")
        w(f"extern int model_{n}_pool_prepare_{b}(int T) __attribute__((weak));")
    w(f"static model_{n}_output_t out_{n}[MODEL_{N}_OUTPUT_SIZE];")
    w(f"static model_{n}_state_t st_{n};")
    for b in BS:
        w(f"static xw_cg_fn fns_{n}_{b}[MODEL_{N}_OP_COUNT + 1];")
    w(f"static void bind_{n}(void *st, void *pool, const xw_call *c)\n{{")
    w(f"    model_{n}_state_t *s = st;")
    w("    s->pool = xw_team_size(c->team) > 1 ? pool : NULL;   /* width 1: NULL, as the generated walker's kind pools */")
    w(f"    s->buf_set = c->inst % model_{n}_n_buf_sets;\n}}")
    w(f"static void begin_{n}(void *st, const xw_call *c)\n{{\n    (void)st; (void)c;")
    for b in BS:
        w(f"    model_{n}_reset_profile_{b}();")
    w("}")
w("static void xwfs_nop(void *st) { (void)st; }")
w(f"static xw_cg_model xwfs_models[{len(nets)}] = {{")
for n in nets:
    N = n.upper()
    fl = ", ".join(f"fns_{n}_{b}" for b in BS)
    w(f'    {{.name = "{n}", .n_units = MODEL_{N}_OP_COUNT + 1, .n_impls = {len(BS)}, .fns = {{{fl}}}, .state = &st_{n},')
    w(f"     .state_size = sizeof(model_{n}_state_t), .bind = bind_{n}, .job_begin = begin_{n}}},")
w("};")
w(f"xw_codegen xwfs_cg = {{{len(nets)}, xwfs_models}};")
w(f'const char *const xwfs_name = "{A.name}";')
w(f"const int xwfs_nent = {len(rows)}, xwfs_nwarm = {nwarm}, xwfs_compact = {int(compact)};")
w("const char *const xwfs_aper[] = {" + "".join(f'"{a}", ' for a in aper) + "NULL};")
w("const char *const xwfs_backends[] = {" + "".join(f'"{b}", ' for b in BS) + "NULL};")
w("")
w("void xwfs_init(void)\n{")
for n in nets:
    N = n.upper()
    w(f"    for (int u = 0; u < MODEL_{N}_OP_COUNT; u++) {{")
    for b in BS:
        w(f"        fns_{n}_{b}[u] = (xw_cg_fn)MODEL_{N}_DISPATCH_FNS_{b.upper()}[u];")
    w("    }")
    for b in BS:
        w(f"    fns_{n}_{b}[MODEL_{N}_OP_COUNT] = xwfs_nop;")
    w(f"    st_{n}.input = model_{n}_test_input;\n    st_{n}.output = out_{n};\n    st_{n}.pool = NULL;")
    for b in BS:
        w(f"    model_{n}_reset_profile_{b}();")
w("}")
# pool weight prepare: one call per (network, impl, width) of the composite dispatches, before t0 (A28)
prep = sorted({(r["net"], r["impl"], len(r["harts"])) for r in rows if len(r["harts"]) > 1 and r["did"] >= 0})
w("int xwfs_prepare(void)\n{\n    int bad = 0, rc;")
for n, b, T in prep:
    w(f"    rc = model_{n}_pool_prepare_{b} ? model_{n}_pool_prepare_{b}({T}) : -1;")
    w(f'    printf("xwfs: pool prepare {n} impl {b} width {T}: %d\\n", rc);')
    w("    if (rc != 0) bad++;")
w("    return bad;\n}")
w("void xwfs_meta(int i, xwfs_entry_meta *m)\n{")
w(f"    const xpurt_sched_entry_t *e = &{upper}_TABLE[i];")
w("    m->network = e->network; m->op = e->op; m->name = e->name; m->core_kind = e->core_kind;")
w("    m->instance = e->instance; m->dispatch_id = e->dispatch_id; m->hart = e->hart;")
w("    m->start_ms = (double)e->start_time_ms; m->dur_ms = (double)e->duration_ms;\n}")
# outputs, golden check, profile, per-instance wall cycles (from the trace: dispatch 0 start -> last dispatch end)
w("void xwfs_print_outputs(const int64_t *st_us, const int64_t *en_us)\n{")
for n in nets:
    N = n.upper()
    w(f"""    printf("=== MODELBLASTER_OUTPUT_BEGIN [{n}] ===\\n");
    {{
        const int _osz = MODEL_{N}_OUTPUT_SIZE;
        if (_osz <= 64) {{
            for (int i = 0; i < _osz; i++) printf("%.9g\\n", (double)out_{n}[i]);
        }} else {{
            double _sum = 0.0, _abs_sum = 0.0, _omax = -1.0 / 0.0, _omin = 1.0 / 0.0;
            for (int i = 0; i < _osz; i++) {{
                double v = (double)out_{n}[i];
                _sum += v; _abs_sum += (v < 0) ? -v : v;
                if (v > _omax) _omax = v;
                if (v < _omin) _omin = v;
            }}
            printf("OUTPUT_SAMPLED size=%d head=8 tail=8\\n", _osz);
            for (int i = 0; i < 8; i++) printf("  [%d] %.9g\\n", i, (double)out_{n}[i]);
            for (int i = _osz - 8; i < _osz; i++) printf("  [%d] %.9g\\n", i, (double)out_{n}[i]);
            printf("OUTPUT_SUMMARY sum=%.6g abs_sum=%.6g min=%.6g max=%.6g\\n", _sum, _abs_sum, _omin, _omax);
        }}
    }}
    printf("=== MODELBLASTER_OUTPUT_END [{n}] ===\\n");
    {{
        const int _osz = MODEL_{N}_OUTPUT_SIZE, _gl = MODEL_{N}_TEST_OUTPUT_LEN, _n = _osz < _gl ? _osz : _gl;
        double _mx = 0.0; long _nd = 0;
        for (int i = 0; i < _n; i++) {{
            double d = (double)out_{n}[i] - (double)model_{n}_test_golden[i];
            if (d < 0) d = -d;
            if (d > _mx) _mx = d;
            if (d != 0.0) _nd++;
        }}
        printf("=== MODELBLASTER_VERIFY [{n}] === max_abs_err=%.9g mismatches=%ld size=%d golden_len=%d\\n", _mx, _nd, _osz, _gl);
    }}
    printf("=== MODELBLASTER_PROFILE_BEGIN [{n}] ===\\n");
    printf("backend,dispatch_id,name,op,shape,cycles\\n");""")
    for b in BS:
        w(f"""    {{
        int nr = 0;
        const model_{n}_op_record_t *r = model_{n}_profile_records_{b}(&nr);
        for (int i = 0; i < nr; i++)
            printf("{b},%d,%s,%s,%s,%lu\\n", r[i].dispatch_id, r[i].name, r[i].op, r[i].shape, r[i].cycles);
    }}""")
    first = [r["id"] for r in rows if r["net"] == n and r["did"] == 0]
    last = [r["id"] for r in rows if r["net"] == n and r["did"] == opc[n] - 1]
    if len(first) == ninst[n] and len(last) == ninst[n]:
        fi = {rows[i]["inst"]: i for i in first}
        la = {rows[i]["inst"]: i for i in last}
        w(f"    printf(\"=== MODELBLASTER_PROFILE_END [{n}] ===\\n\");\n    {{\n        unsigned long mx = 0;")
        w(f"        static const int f_[{ninst[n]}] = {{{', '.join(str(fi[k]) for k in range(ninst[n]))}}};")
        w(f"        static const int l_[{ninst[n]}] = {{{', '.join(str(la[k]) for k in range(ninst[n]))}}};")
        w(f"""        for (int k = 0; k < {ninst[n]}; k++) {{
            unsigned long wc = en_us[l_[k]] > st_us[f_[k]] ? (unsigned long)(en_us[l_[k]] - st_us[f_[k]]) : 0;
            printf("=== MODELBLASTER_WALL_CYCLES_INST [{n}#%d] === %lu\\n", k, wc);
            if (wc > mx) mx = wc;
        }}
        printf("=== MODELBLASTER_WALL_CYCLES [{n}] === %lu\\n", mx);
    }}""")
    else:
        w(f"    printf(\"=== MODELBLASTER_PROFILE_END [{n}] ===\\n\");")
w("}")
open(os.path.join(A.out_dir, "xwfs_glue.c"), "w").write("\n".join(L) + "\n")
open(os.path.join(A.out_dir, "xwfs_cfg.h"), "w").write(
    f"/* generated by xw_zephyr_ingest.py */\n#define XWFS_HAVE_WARM {int(bool(A.warm))}\n")
print(f"{A.name}: " + " ".join(f"{k}={v}" for k, v in stats.items()) + f" warm={nwarm} compact={int(compact)} H={H:.3f}",
      file=sys.stderr)
