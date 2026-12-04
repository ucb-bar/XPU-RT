#!/usr/bin/env python3
"""Linux driver of the canonical walker with the codegen executor, for a ModelBlaster codegen walker build (K1 route b).

  xw_codegen_main.py OBJ_DIR OUT.c --models m1,m2,... --backend rvv_x60 [--nm riscv64-...-nm]

OBJ_DIR holds the build's per-model objects (<m>_<backend>_model.o, _kernels.o, _weights.o, _buffers.o, _test_io.o).
The generated model API is read from the objects' symbols (nm -S): MODEL_<M>_DISPATCH_FNS_<BACKEND> (OP_COUNT =
size / 8), model_<m>_test_input, model_<m>_test_golden (int8 outputs: OUTPUT_SIZE = golden bytes),
model_<m>_n_buf_sets. The state layout is generate_skeleton.py's model_<m>_state_t {input, output, pool, buf_set}.
Each DISPATCH_FNS table gets a no-op unit at index OP_COUNT for the table's zero-cost entries (dispatch_id -1).
The driver prints the legacy walker's markers: MODELBLASTER_VERIFY (instance 0 vs the golden), MODELBLASTER_OUTPUT
(the last job's output, the same sampled format), and writes the canonical walker trace OUT.<i>.csv.
Run: ./xw_k1cg TABLE.txt OUTPREFIX [--fifo N] [--spin-us 20] [--team-spin-us 200]

Optional (hw-suite K1 P3, 2026-12-04; unset = the output above, byte-unchanged):
  --impls NAME=SPEC,...   the model's implementations in table IMPL order (MMTABLE 3 per-entry impl): SPEC = a backend
                          (e.g. rvv_x60: its DISPATCH_FNS table) or mix:PICKS.json:KEY (per unit, the backend named by
                          PICKS[<model>][KEY][unit], e.g. the per-dispatch min(rvv, ime) of one team width); --backend is
                          then unused. Every backend named is read from <m>_<backend>_model.o.
  --replicas M=N,...      also register M_r1 .. M_r(N-1): replica k of M from <m>_r<k>_<backend>_model.o / <m>_r<k>_buffers.o
                          (OBJ_DIR/r<k>/ or OBJ_DIR), whose global symbols are M's with the suffix _r<k> (objcopy
                          --redefine-syms: own activation buffers, same code); test input / golden are M's.
  --obj-dirs D1,D2        extra object dirs searched after OBJ_DIR (e.g. the replica dirs).
  --cli mm                emit the plan interpreter's walker command line instead of TABLE OUTPREFIX:
                          ./xw mm --tables T[,T2] [--models FILE] [--out PREFIX] [--fifo N] [--shed N] [--team-dyn N]
                          [--spin-us U] [--team-spin-us U] [--grace-s S] [--dump PREFIX]; FILE's "model NAME ..." lines name
                          models that must be compiled in (MMMODEL lines; other lines ignored); --dump writes each model's
                          last completed output to PREFIX.<model>.out; OUT.<t>.csv and OUT.<t>.stat0 / .stat1 as the
                          interpreter walker writes them.
  --cli lib               (hw-suite K1 v4) no main: the registry for the interp walker's `cg` model type (Makefile CG=),
                          const xw_codegen *xw_cg_lib(void) (setup on the first call), xw_cg_lib_dump(k, FILE *) (model k's
                          last completed output) and xw_cg_lib_verify(void) (the MODELBLASTER_VERIFY lines).
"""
import argparse
import re
import subprocess

ap = argparse.ArgumentParser()
ap.add_argument("obj_dir"); ap.add_argument("out")
ap.add_argument("--models", required=True); ap.add_argument("--backend", default="rvv_x60")
ap.add_argument("--nm", default="nm")
ap.add_argument("--allow-serial", action="store_true", help="accept model objects built without the pool path")
ap.add_argument("--stage", default="", help="dirs with <m>_model.h (comma list): MODEL_<M>_OUTPUT_SIZE gives the element size (golden bytes / size: 1 int8, 4 float)")
ap.add_argument("--impls", default="", help="NAME=BACKEND|mix:PICKS.json:KEY,... (see the docstring)")
ap.add_argument("--replicas", default="", help="M=N,... (see the docstring)")
ap.add_argument("--obj-dirs", default="", help="extra object dirs (comma list)")
ap.add_argument("--cli", default="", choices=["", "mm", "lib"])
A = ap.parse_args()
import json
import os
DIRS = [A.obj_dir] + [d for d in A.obj_dirs.split(",") if d]


def obj(f):
    for d in DIRS:
        if os.path.exists(f"{d}/{f}"):
            return f"{d}/{f}"
    return f"{A.obj_dir}/{f}"


IMPLS = []                                    # [(name, backend or None, (picks file, key) or None)]
for it in [x for x in A.impls.split(",") if x]:
    n, sp = it.split("=", 1)
    IMPLS.append((n, None, tuple(sp.split(":", 2)[1:])) if sp.startswith("mix:") else (n, sp, None))
REP = {a: int(b) for a, b in (x.split("=") for x in A.replicas.split(",") if x)}
PICKS = {}
models = A.models.split(",")
BS = A.backend.upper()
BACKENDS = [A.backend] if not IMPLS else sorted({b for _, b, _ in IMPLS if b} | {
    b for _, _, pk in IMPLS if pk for m_ in models for b in json.load(open(pk[0]))[m_][pk[1]]})
# hw-suite K1 v4: --per-model-backends = each model reads only the backends its own impls name (models built with different
# backend sets, e.g. per-width sharded P6 objects next to the P3 nets); unset = every model reads every backend (unchanged)
PERMODEL = os.environ.get("XW_CG_PER_MODEL_BACKENDS") == "1"
def backends_of(m_):
    if not (IMPLS and PERMODEL):
        return BACKENDS
    return sorted({b for _, b, _ in IMPLS if b} | {b for _, _, pk in IMPLS if pk for b in json.load(open(pk[0]))[m_][pk[1]]})
info = {}
for m0 in models:
  for r in range(REP.get(m0, 1)):
    m = m0 if r == 0 else f"{m0}_r{r}"
    sfx = "" if r == 0 else f"_r{r}"
    syms = {}
    BK = backends_of(m0)
    for f in [f"{m}_{b}_model.o" for b in BK] + [f"{m0}_test_io.o", f"{m}_buffers.o"]:
        out = subprocess.run([A.nm, "-S", "--defined-only", obj(f)], capture_output=True, text=True).stdout
        for line in out.splitlines():
            p = line.split()
            if len(p) == 4:
                syms[p[3]] = int(p[1], 16)
    M = m0.upper()
    fns = f"MODEL_{M}_DISPATCH_FNS_{BS}"
    tabs = {b: f"MODEL_{M}_DISPATCH_FNS_{b.upper()}{sfx}" for b in BK}
    if IMPLS:
        for b, t in tabs.items():
            assert t in syms, (m, t)
        fns = tabs[BK[0]]
        ops = {syms[t] // 8 for t in tabs.values()}
        assert len(ops) == 1, (m, ops)
    assert fns in syms, (m, fns)
    # objects compiled without -DMODELBLASTER_USE_POOL run every parallel_<op> serially (bit-identical, but a gang
    # dispatch then uses one core); the walker builds compile model.c with the pool path, so refuse such objects
    for b in BK:
        und = subprocess.run([A.nm, "-u", obj(f"{m}_{b}_model.o")], capture_output=True, text=True).stdout
        if "modelblaster_pool_parallelize_1d" not in und and not A.allow_serial:
            raise SystemExit(f"{m}: {m}_{b}_model.o has no pool path (built without MODELBLASTER_USE_POOL); "
                             "use the walker build's objects, or --allow-serial")
    m_io = m0
    gb = syms[f"model_{m_io}_test_golden"]
    osz = gb
    for d in [x for x in A.stage.split(",") if x]:
        try:
            mm = re.search(rf"#define MODEL_{M}_OUTPUT_SIZE\s+(\d+)", open(f"{d}/{m_io}_model.h").read())
        except OSError:
            continue
        if mm:
            osz = int(mm.group(1)); break
    es = gb // osz
    assert es in (1, 4) and es * osz == gb, (m, gb, osz)
    info[m] = dict(op=syms[fns] // 8, fns=fns, out=osz, gbytes=gb, ty="float" if es == 4 else "int8_t",
                   inp=syms[f"model_{m_io}_test_input"], nbuf=f"model_{m0}_n_buf_sets{sfx}" in syms, nbsym=f"model_{m0}_n_buf_sets{sfx}",
                   io=m_io, sfx=sfx, base=m0, tabs=tabs)
    if IMPLS:
        impl_fns = []
        for n, b, pk in IMPLS:
            if b:
                impl_fns.append([tabs[b]] * info[m]["op"])
            else:
                L = json.load(open(pk[0]))[m0][pk[1]]
                assert len(L) == info[m]["op"], (m, n, len(L))
                impl_fns.append([tabs[x] for x in L])
        info[m]["impl_fns"] = impl_fns
EXT = bool(IMPLS or REP or A.cli)
if not EXT:
    c = ["/* generated by runtime/walker/tools/xw_codegen_main.py -- do not edit */",
         "#include <stdatomic.h>", "#include <stdint.h>", "#include <stdio.h>", "#include <stdlib.h>", "#include <string.h>",
         '#include "xw.h"', '#include "xw_os.h"', '#include "xw_exec_codegen.h"', "",
         "typedef struct { const void *input; void *output; void *pool; int buf_set; } mb_state;   /* model_<m>_state_t */",
         "static void nop_unit(void *s) { (void)s; }", ""]
    for m, i in info.items():
        c += [f"extern void (*const {i['fns']}[{i['op']}])(void *);",
              f"extern const int8_t model_{m}_test_input[{i['inp']}];",
              f"extern const {i['ty']} model_{m}_test_golden[{i['out']}];"]
        if i["nbuf"]:
            c.append(f"extern const int model_{m}_n_buf_sets;")
        c += [f"static {i['ty']} out_{m}[{i['out']}];",
              f"static mb_state st_{m};",
              f"static xw_cg_fn fns_{m}[{i['op'] + 1}];",
              f"static double vabs_{m}; static int vready_{m};",
              f"static void bind_{m}(void *s, void *pool, const xw_call *c) {{ mb_state *st = s; st->pool = pool; "
              f"st->buf_set = c->inst % {'model_' + m + '_n_buf_sets' if i['nbuf'] else '1'}; }}",
              f"static _Atomic int done_{m};   /* instance 0's completed real units (outputs come from parallel heads) */",
              f"static void end_{m}(void *s, const xw_call *c) {{ (void)s; if (c->inst || c->epoch) return; "
              f"int u1 = c->u1 < {i['op']} ? c->u1 : {i['op']}; int n = u1 > c->u0 ? u1 - c->u0 : 0; "
              f"if (!n || atomic_fetch_add(&done_{m}, n) + n != {i['op']}) return; double mx = 0; "
              f"for (int k = 0; k < {i['out']}; k++) {{ double d = (double)out_{m}[k] - (double)model_{m}_test_golden[k]; "
              f"if (d < 0) d = -d; if (d > mx) mx = d; }} vabs_{m} = mx; vready_{m} = 1; }}", ""]
    c += [f"static xw_cg_model g_models[{len(info)}];", "static void setup(void)", "{"]
    for k, (m, i) in enumerate(info.items()):
        c += [f"    st_{m}.input = model_{m}_test_input; st_{m}.output = out_{m};",
              f"    for (int u = 0; u < {i['op']}; u++) fns_{m}[u] = (xw_cg_fn){i['fns']}[u];",
              f"    fns_{m}[{i['op']}] = nop_unit;",
              f"    g_models[{k}] = (xw_cg_model){{.name = \"{m}\", .n_units = {i['op'] + 1}, .job_units = {i['op']}, "
              f".n_impls = 1, .fns = {{fns_{m}}}, .state = &st_{m}, .state_size = sizeof(mb_state), .bind = bind_{m}, "
              f".entry_end = end_{m}}};"]
    c += ["}", "", "#define PRINT_OUT(m, o, n) do { \\",
          '    printf("=== MODELBLASTER_OUTPUT_BEGIN [%s] ===\\n", m); \\',
          '    if ((n) <= 64) for (int i = 0; i < (n); i++) printf("%.9g\\n", (double)(o)[i]); \\',
          "    else { \\",
          "        double s_ = 0, a_ = 0, mx_ = -1.0 / 0.0, mn_ = 1.0 / 0.0; \\",
          "        for (int i = 0; i < (n); i++) { double v = (o)[i]; s_ += v; a_ += v < 0 ? -v : v; if (v > mx_) mx_ = v; if (v < mn_) mn_ = v; } \\",
          '        printf("OUTPUT_SAMPLED size=%d head=8 tail=8\\n", (n)); \\',
          '        for (int i = 0; i < 8; i++) printf("  [%d] %.9g\\n", i, (double)(o)[i]); \\',
          '        for (int i = (n) - 8; i < (n); i++) printf("  [%d] %.9g\\n", i, (double)(o)[i]); \\',
          '        printf("OUTPUT_SUMMARY sum=%.6g abs_sum=%.6g min=%.6g max=%.6g\\n", s_, a_, mn_, mx_); \\',
          "    } \\",
          '    printf("=== MODELBLASTER_OUTPUT_END [%s] ===\\n", m); } while (0)', "",
          "static const char *g_out;",
          "static void done(void *ctx, int t, const xw_table *T)", "{",
          "    (void)ctx; char p[600]; snprintf(p, sizeof p, \"%s.%d.csv\", g_out, t); xw_trace_write_csv(T, p, \"xw\");", "}",
          "", "int main(int argc, char **argv)", "{",
          '    if (argc < 3) { fprintf(stderr, "usage: %s TABLE OUTPREFIX [--fifo N]\\n", argv[0]); return 2; }',
          "    setvbuf(stdout, NULL, _IOLBF, 0);",
          "    setup();", "    g_out = argv[2];",
          "    xw_platform pf; xw_platform_flat(&pf);",
          "    xw_config cfg; xw_config_default(&cfg); cfg.tag = \"xw\"; cfg.stack_bytes = 8u << 20;",
          "    for (int i = 3; i + 1 < argc; i += 2) {",
          "        if (!strcmp(argv[i], \"--fifo\")) cfg.fifo = atoi(argv[i + 1]);",
          "        if (!strcmp(argv[i], \"--spin-us\")) cfg.spin_ns = (int64_t)(atof(argv[i + 1]) * 1e3);",
          "        if (!strcmp(argv[i], \"--team-spin-us\")) cfg.team_spin_ns = (int64_t)(atof(argv[i + 1]) * 1e3);",
          "    }",
          f"    static xw_codegen cg = {{{len(info)}, g_models}};",
          "    xw_exec ex; xw_codegen_exec(&cg, &ex);",
          "    xw_table_desc *d = xw_table_read_text(argv[1], \"xw\");",
          "    xw_table *T = d ? xw_table_bind(d, &ex, &pf, &cfg) : NULL;",
          "    if (!T) return 2;",
          "    xw_hooks hk = {.table_done = done};",
          "    const int rc = xw_run(&T, 1, &ex, &pf, &cfg, &hk);"]
    for m, i in info.items():
        c += [f'    printf("=== MODELBLASTER_VERIFY [{m}] === max_abs_err=%.9g max_rel_err=%.9g n=%d instance=0 ready=%d\\n", '
              f'vabs_{m}, 0.0, {i["out"]}, vready_{m});',
              f'    PRINT_OUT("{m}", out_{m}, {i["out"]});']
    c += ["    return rc;", "}", ""]
else:
    # hw-suite K1 P3 (--impls / --replicas / --cli mm): per-entry implementations, replica models, the mm command line
    NI = len(IMPLS) if IMPLS else 1
    assert NI <= 8, "XW_CG_MAXIMPL is 8"
    c = ["/* generated by runtime/walker/tools/xw_codegen_main.py -- do not edit */",
         "/* models: " + ", ".join(info) + (("; impls: " + ", ".join(f"{j}={n}" for j, (n, _, _) in enumerate(IMPLS))) if IMPLS else "")
         + " */",
         "#include <stdatomic.h>", "#include <stdint.h>", "#include <stdio.h>", "#include <stdlib.h>", "#include <string.h>",
         '#include "xw.h"', '#include "xw_os.h"', '#include "xw_exec_codegen.h"', "",
         "typedef struct { const void *input; void *output; void *pool; int buf_set; } mb_state;   /* model_<m>_state_t */",
         "typedef void (*mb_fn)(void *);",
         "static void nop_unit(void *s) { (void)s; }", ""]
    decl = set()
    for m, i in info.items():
        tl = sorted(set(i["tabs"].values())) if IMPLS else [i["fns"]]
        for t in tl:
            if t not in decl:
                c.append(f"extern void (*const {t}[{i['op']}])(void *);"); decl.add(t)
        if i["io"] not in decl:
            c += [f"extern const int8_t model_{i['io']}_test_input[{i['inp']}];",
                  f"extern const {i['ty']} model_{i['io']}_test_golden[{i['out']}];"]
            decl.add(i["io"])
        if i["nbuf"]:
            c.append(f"extern const int {i['nbsym']};")
        c += [f"static {i['ty']} out_{m}[{i['out']}];",
              f"static mb_state st_{m};"]
        c += [f"static xw_cg_fn fns_{m}_{j}[{i['op'] + 1}];" for j in range(NI)]
        c += [f"static double vabs_{m}; static int vready_{m};",
              f"static void bind_{m}(void *s, void *pool, const xw_call *c) {{ mb_state *st = s; st->pool = pool; "
              f"st->buf_set = c->inst % {i['nbsym'] if i['nbuf'] else '1'}; }}",
              f"static _Atomic int done_{m};   /* instance 0's completed real units (outputs come from parallel heads) */",
              f"static void end_{m}(void *s, const xw_call *c) {{ (void)s; if (c->inst || c->epoch) return; "
              f"int u1 = c->u1 < {i['op']} ? c->u1 : {i['op']}; int n = u1 > c->u0 ? u1 - c->u0 : 0; "
              f"if (!n || atomic_fetch_add(&done_{m}, n) + n != {i['op']}) return; double mx = 0; "
              f"for (int k = 0; k < {i['out']}; k++) {{ double d = (double)out_{m}[k] - (double)model_{i['io']}_test_golden[k]; "
              f"if (d < 0) d = -d; if (d > mx) mx = d; }} vabs_{m} = mx; vready_{m} = 1; }}"]
        if IMPLS:   # per impl: the backend table of every unit (index into bt_<m>)
            bl = sorted(set(i["tabs"].values()))
            c.append(f"static const mb_fn *const bt_{m}[{len(bl)}] = {{" + ", ".join(f"(const mb_fn *){t}" for t in bl) + "};")
            for j, L in enumerate(i["impl_fns"]):
                c.append(f"static const unsigned char pk_{m}_{j}[{i['op']}] = {{" + ",".join(str(bl.index(t)) for t in L) + "};")
        c.append("")
    c += [f"static xw_cg_model g_models[{len(info)}];", "static void setup(void)", "{"]
    for k, (m, i) in enumerate(info.items()):
        c.append(f"    st_{m}.input = model_{i['io']}_test_input; st_{m}.output = out_{m};")
        for j in range(NI):
            src = f"bt_{m}[pk_{m}_{j}[u]][u]" if IMPLS else f"{i['fns']}[u]"
            c += [f"    for (int u = 0; u < {i['op']}; u++) fns_{m}_{j}[u] = (xw_cg_fn){src};",
                  f"    fns_{m}_{j}[{i['op']}] = nop_unit;"]
        c.append(f"    g_models[{k}] = (xw_cg_model){{.name = \"{m}\", .n_units = {i['op'] + 1}, .job_units = {i['op']}, "
                 f".n_impls = {NI}, .fns = {{" + ", ".join(f"fns_{m}_{j}" for j in range(NI)) + f"}}, .state = &st_{m}, "
                 f".state_size = sizeof(mb_state), .bind = bind_{m}, .entry_end = end_{m}}};")
    c += ["}", "", "#define PRINT_OUT(m, o, n) do { \\",
          '    printf("=== MODELBLASTER_OUTPUT_BEGIN [%s] ===\\n", m); \\',
          '    if ((n) <= 64) for (int i = 0; i < (n); i++) printf("%.9g\\n", (double)(o)[i]); \\',
          "    else { \\",
          "        double s_ = 0, a_ = 0, mx_ = -1.0 / 0.0, mn_ = 1.0 / 0.0; \\",
          "        for (int i = 0; i < (n); i++) { double v = (o)[i]; s_ += v; a_ += v < 0 ? -v : v; if (v > mx_) mx_ = v; if (v < mn_) mn_ = v; } \\",
          '        printf("OUTPUT_SAMPLED size=%d head=8 tail=8\\n", (n)); \\',
          '        for (int i = 0; i < 8; i++) printf("  [%d] %.9g\\n", i, (double)(o)[i]); \\',
          '        for (int i = (n) - 8; i < (n); i++) printf("  [%d] %.9g\\n", i, (double)(o)[i]); \\',
          '        printf("OUTPUT_SUMMARY sum=%.6g abs_sum=%.6g min=%.6g max=%.6g\\n", s_, a_, mn_, mx_); \\',
          "    } \\",
          '    printf("=== MODELBLASTER_OUTPUT_END [%s] ===\\n", m); } while (0)', "",
          "static const char *g_out;",
          "static void done(void *ctx, int t, const xw_table *T)", "{",
          "    (void)ctx; char p[600]; snprintf(p, sizeof p, \"%s.%d.csv\", g_out, t); xw_trace_write_csv(T, p, \"xw\");", "}", ""]
    if A.cli == "lib":   # registry only (hw-suite K1 v4): drop the driver-only helpers, export the registry
        k0 = next(j for j, l in enumerate(c) if l.startswith("#define PRINT_OUT"))
        c = c[:k0]
        c += [f"static xw_codegen g_cg = {{{len(info)}, g_models}};",
              "const xw_codegen *xw_cg_lib(void) { static int s; if (!s) { setup(); s = 1; } return &g_cg; }",
              "void xw_cg_lib_dump(int k, FILE *f)", "{", "    switch (k) {"]
        for k, (m, i) in enumerate(info.items()):
            c.append(f"    case {k}: fwrite(out_{m}, sizeof out_{m}[0], {i['out']}, f); break;")
        c += ["    default: break;", "    }", "}", "void xw_cg_lib_verify(void)", "{"]
        for m, i in info.items():
            c += [f'    if (atomic_load(&done_{m})) printf("=== MODELBLASTER_VERIFY [{m}] === max_abs_err=%.9g max_rel_err=%.9g n=%d instance=0 ready=%d\\n", '
                  f'vabs_{m}, 0.0, {i["out"]}, vready_{m});']
        c += ["}", ""]
    elif A.cli == "mm":
        c += ["static const char *argval(int argc, char **argv, const char *k, const char *d)", "{",
              "    for (int i = 2; i + 1 < argc; i++) if (!strcmp(argv[i], k)) return argv[i + 1];", "    return d;", "}",
              "static void snap_stat(const char *path)", "{",
              "    FILE *i = fopen(\"/proc/stat\", \"r\"), *o = fopen(path, \"w\"); char line[512];",
              "    if (i && o) while (fgets(line, sizeof line, i)) if (!strncmp(line, \"cpu\", 3) && line[3] >= '0' && line[3] <= '9') fputs(line, o);",
              "    if (i) fclose(i);", "    if (o) fclose(o);", "}",
              "static void hk_window(void *ctx, int t, int which)", "{",
              "    (void)ctx; char p[600]; snprintf(p, sizeof p, \"%s.%d.stat%d\", g_out, t, which); snap_stat(p);", "}",
              "", "int main(int argc, char **argv)", "{",
              '    if (argc < 2 || strcmp(argv[1], "mm")) { fprintf(stderr, "usage: %s mm --tables T[,T2] [--models F] [--out P] [--fifo N] [--shed N] '
              '[--team-dyn N] [--spin-us U] [--team-spin-us U] [--grace-s S] [--dump P]\\n", argv[0]); return 2; }',
              "    setvbuf(stdout, NULL, _IOLBF, 0);",
              "    setup();", "    g_out = argval(argc, argv, \"--out\", \"mm\");",
              f"    static xw_codegen cg = {{{len(info)}, g_models}};",
              "    const char *mf = argval(argc, argv, \"--models\", NULL);",
              "    if (mf) {   /* every model line must name a compiled-in model */",
              "        FILE *f = fopen(mf, \"r\"); char line[4096], nm[128];",
              "        if (!f) { fprintf(stderr, \"xw: cannot open %s\\n\", mf); return 2; }",
              "        while (fgets(line, sizeof line, f)) {",
              "            if (strncmp(line, \"model \", 6) || sscanf(line + 6, \"%127s\", nm) != 1) continue;",
              "            int k = -1; for (int i = 0; i < cg.n; i++) if (!strcmp(g_models[i].name, nm)) k = i;",
              "            if (k < 0) { fprintf(stderr, \"xw: model %s is not compiled into this walker\\n\", nm); fclose(f); return 2; }",
              "            printf(\"MMMODEL %s units=%d impls=%d codegen\\n\", nm, g_models[k].job_units, g_models[k].n_impls);",
              "        }", "        fclose(f);", "    }",
              "    xw_platform pf; xw_platform_flat(&pf);",
              "    xw_config cfg; xw_config_default(&cfg); cfg.tag = \"xw\"; cfg.stack_bytes = 8u << 20;",
              "    cfg.fifo = atoi(argval(argc, argv, \"--fifo\", \"0\"));",
              "    cfg.shed = atoi(argval(argc, argv, \"--shed\", \"0\"));",
              "    cfg.team_dyn = atoi(argval(argc, argv, \"--team-dyn\", \"0\"));",
              "    cfg.spin_ns = (int64_t)(atof(argval(argc, argv, \"--spin-us\", \"20\")) * 1e3);",
              "    cfg.team_spin_ns = (int64_t)(atof(argval(argc, argv, \"--team-spin-us\", \"200\")) * 1e3);",
              "    cfg.grace_s = atof(argval(argc, argv, \"--grace-s\", \"5\"));",
              "    printf(\"XWCG fifo=%d shed=%d team_dyn=%d spin_us=%.0f team_spin_us=%.0f\\n\", cfg.fifo, cfg.shed, cfg.team_dyn, "
              "cfg.spin_ns / 1e3, cfg.team_spin_ns / 1e3);",
              "    xw_exec ex; xw_codegen_exec(&cg, &ex);",
              "    const char *tf = argval(argc, argv, \"--tables\", NULL);",
              "    if (!tf) { fprintf(stderr, \"xw: --tables\\n\"); return 2; }",
              "    char buf[8192]; snprintf(buf, sizeof buf, \"%s\", tf);",
              "    xw_table *tabs[64]; int ntab = 0;",
              "    for (char *sv = NULL, *t = strtok_r(buf, \",\", &sv); t && ntab < 64; t = strtok_r(NULL, \",\", &sv)) {",
              "        xw_table_desc *d = xw_table_read_text(t, \"xw\");",
              "        if (!d || !(tabs[ntab++] = xw_table_bind(d, &ex, &pf, &cfg))) return 2;",
              "    }",
              "    xw_hooks hk = {.window = hk_window, .table_done = done};",
              "    const int rc = xw_run(tabs, ntab, &ex, &pf, &cfg, &hk);"]
        for m, i in info.items():
            c += [f'    printf("=== MODELBLASTER_VERIFY [{m}] === max_abs_err=%.9g max_rel_err=%.9g n=%d instance=0 ready=%d\\n", '
                  f'vabs_{m}, 0.0, {i["out"]}, vready_{m});']
        c += ["    const char *dp = argval(argc, argv, \"--dump\", NULL);",
              "    if (dp) {   /* the output of each model's last completed job */"]
        for m, i in info.items():
            c += [f"        {{ char p[600]; snprintf(p, sizeof p, \"%s.{m}.out\", dp); FILE *f = fopen(p, \"wb\"); "
                  f"if (f) {{ fwrite(out_{m}, sizeof out_{m}[0], {i['out']}, f); fclose(f); }} }}"]
        c += ["    }", "    return rc;", "}", ""]
    else:
        c += ["int main(int argc, char **argv)", "{",
              '    if (argc < 3) { fprintf(stderr, "usage: %s TABLE OUTPREFIX [--fifo N]\\n", argv[0]); return 2; }',
              "    setvbuf(stdout, NULL, _IOLBF, 0);",
              "    setup();", "    g_out = argv[2];",
              "    xw_platform pf; xw_platform_flat(&pf);",
              "    xw_config cfg; xw_config_default(&cfg); cfg.tag = \"xw\"; cfg.stack_bytes = 8u << 20;",
              "    for (int i = 3; i + 1 < argc; i += 2) {",
              "        if (!strcmp(argv[i], \"--fifo\")) cfg.fifo = atoi(argv[i + 1]);",
              "        if (!strcmp(argv[i], \"--spin-us\")) cfg.spin_ns = (int64_t)(atof(argv[i + 1]) * 1e3);",
              "        if (!strcmp(argv[i], \"--team-spin-us\")) cfg.team_spin_ns = (int64_t)(atof(argv[i + 1]) * 1e3);",
              "    }",
              f"    static xw_codegen cg = {{{len(info)}, g_models}};",
              "    xw_exec ex; xw_codegen_exec(&cg, &ex);",
              "    xw_table_desc *d = xw_table_read_text(argv[1], \"xw\");",
              "    xw_table *T = d ? xw_table_bind(d, &ex, &pf, &cfg) : NULL;",
              "    if (!T) return 2;",
              "    xw_hooks hk = {.table_done = done};",
              "    const int rc = xw_run(&T, 1, &ex, &pf, &cfg, &hk);"]
        for m, i in info.items():
            c += [f'    printf("=== MODELBLASTER_VERIFY [{m}] === max_abs_err=%.9g max_rel_err=%.9g n=%d instance=0 ready=%d\\n", '
                  f'vabs_{m}, 0.0, {i["out"]}, vready_{m});',
                  f'    PRINT_OUT("{m}", out_{m}, {i["out"]});']
        c += ["    return rc;", "}", ""]
open(A.out, "w").write("\n".join(c))
print({m: (i["op"], i["out"]) for m, i in info.items()})
