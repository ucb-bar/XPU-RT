/* xw_table_text.c -- MMTABLE text tables and CSV traces (hosted builds).
 *
 * The text format is the legacy interpreter walker's (versions 1-3; DESIGN.md "Table format"): '#' lines are comments, the rest is one
 * whitespace-separated token stream. Unhosted targets (Zephyr) use a C array generated from the same text by
 * tools/xw_table.py to-c and never link this file.
 */
#include "xw.h"
#include "xw_os.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct { char *s; const char *path, *tag; int bad; } tok_t;

static char *next_tok(tok_t *t)
{
    while (*t->s == ' ' || *t->s == '\t' || *t->s == '\n' || *t->s == '\r') t->s++;
    if (!*t->s) return NULL;
    char *b = t->s;
    while (*t->s && *t->s != ' ' && *t->s != '\t' && *t->s != '\n' && *t->s != '\r') t->s++;
    if (*t->s) *t->s++ = 0;
    return b;
}
static int key(tok_t *t, const char *k)
{
    const char *x = next_tok(t);
    return x && !strcmp(x, k);
}
static int geti(tok_t *t, int *v)
{
    const char *x = next_tok(t);
    if (!x) return 0;
    char *end;
    const long l = strtol(x, &end, 10);
    if (*end) return 0;
    *v = (int)l;
    return 1;
}
static int getd(tok_t *t, double *v)
{
    const char *x = next_tok(t);
    if (!x) return 0;
    char *end;
    *v = strtod(x, &end);
    return !*end;
}
static char *gets_(tok_t *t, size_t max)
{
    const char *x = next_tok(t);
    if (!x || strlen(x) >= max) return NULL;
    return strdup(x);
}
static void *die(tok_t *t, const char *what)
{
    fprintf(stderr, "%s: %s in %s\n", t->tag, what, t->path);
    return NULL;
}

xw_table_desc *xw_table_read_text(const char *path, const char *tag)
{
    tok_t t = {0};
    t.path = path;
    t.tag = tag;
    FILE *f0 = fopen(path, "r");
    if (!f0) return die(&t, "cannot open");
    size_t cap = 1 << 20, len = 0;
    char *txt = malloc(cap), line[1 << 16];
    while (fgets(line, sizeof line, f0)) {
        if (line[0] == '#') continue;
        const size_t n = strlen(line);
        if (len + n + 1 > cap) { cap = 2 * (len + n + 1); txt = realloc(txt, cap); }
        memcpy(txt + len, line, n);
        len += n;
    }
    txt[len] = 0;
    fclose(f0);
    t.s = txt;
    xw_table_desc *D = calloc(1, sizeof *D);
    D->path = strdup(path);
    if (!key(&t, "MMTABLE") || !geti(&t, &D->version)) return die(&t, "not a table");
    if (D->version < 1 || D->version > 3) return die(&t, "table version");
    if (!key(&t, "hyper_ms") || !getd(&t, &D->hyper_ms) || !key(&t, "epochs") || !geti(&t, &D->epochs) ||
        !key(&t, "warm") || !geti(&t, &D->warm) || !key(&t, "dur_s") || !getd(&t, &D->dur_s))
        return die(&t, "bad header");
    if (!key(&t, "nodes") || !geti(&t, &D->nnodes) || D->nnodes < 0) return die(&t, "nodes");
    xw_node_desc *nodes = calloc((size_t)D->nnodes + 1, sizeof *nodes);
    D->nodes = nodes;
    for (int i = 0; i < D->nnodes; i++) {
        if (!key(&t, "node") || !(nodes[i].name = gets_(&t, 32)) || !(nodes[i].model = gets_(&t, 32)) ||
            !getd(&t, &nodes[i].period_ms) || !getd(&t, &nodes[i].deadline_ms))
            return die(&t, "node line");
        /* MMTABLE 2 (A16a): a fifth field per node, the S8 lane boost (0 = shared walker) */
        if (D->version >= 2 && (!geti(&t, &nodes[i].lane) || nodes[i].lane < 0)) return die(&t, "node lane");
    }
    if (!key(&t, "jobs") || !geti(&t, &D->njobs) || !key(&t, "entries") || !geti(&t, &D->nent) || D->nent < 0)
        return die(&t, "jobs/entries");
    xw_entry_desc *ent = calloc((size_t)D->nent + 1, sizeof *ent);
    D->ent = ent;
    for (int i = 0; i < D->nent; i++) {
        xw_entry_desc *e = &ent[i];
        if (!key(&t, "e") || !geti(&t, &e->id) || !geti(&t, &e->node) || !geti(&t, &e->inst) || !geti(&t, &e->group) ||
            !geti(&t, &e->job) || !geti(&t, &e->u0) || !geti(&t, &e->u1) || !getd(&t, &e->start_ms) ||
            !getd(&t, &e->dur_ms) || !getd(&t, &e->rem_ms) || !getd(&t, &e->rel_ms) || !getd(&t, &e->dl_ms) ||
            !geti(&t, &e->root) || !geti(&t, &e->ncpu) || e->id != i || e->ncpu < 1 || e->ncpu > XW_MAXH ||
            e->node < 0 || e->node >= D->nnodes)
            return die(&t, "entry line");
        for (int c = 0; c < e->ncpu; c++) {
            int v;
            if (!geti(&t, &v) || v < 0 || v >= XW_MAXH) return die(&t, "entry cpus");
            e->cpus[c] = (int8_t)v;
        }
        if (!geti(&t, &e->npred) || e->npred < 0 || e->npred > XW_MAXPRED) return die(&t, "entry preds");
        for (int p = 0; p < e->npred; p++)
            if (!geti(&t, &e->pred[p]) || !geti(&t, &e->eoff[p])) return die(&t, "entry pred");
        /* MMTABLE 3 (A43a): one IMPL field after the preds (0 = default implementation) */
        e->impl = 0;
        if (D->version >= 3 && (!geti(&t, &e->impl) || e->impl < 0)) return die(&t, "entry impl");
    }
    if (!key(&t, "lists") || !geti(&t, &D->nlists) || D->nlists < 0) return die(&t, "lists");
    xw_list_desc *lists = calloc((size_t)D->nlists + 1, sizeof *lists);
    D->lists = lists;
    for (int i = 0; i < D->nlists; i++) {
        if (!key(&t, "l") || !geti(&t, &lists[i].label) || !geti(&t, &lists[i].n) || lists[i].n < 0)
            return die(&t, "list line");
        int32_t *ids = calloc((size_t)lists[i].n + 1, sizeof(int32_t));
        for (int k = 0; k < lists[i].n; k++) {
            int v;
            if (!geti(&t, &v) || v < 0 || v >= D->nent) return die(&t, "list entry");
            ids[k] = v;
        }
        lists[i].ids = ids;
    }
    free(txt);
    return D;
}

int xw_trace_write_csv(const xw_table *T, const char *path, const char *tag)
{
    FILE *f = fopen(path, "w");
    if (!f) { fprintf(stderr, "%s: cannot write %s\n", tag, path); return -1; }
    const xw_table_desc *D = T->d;
    fprintf(f, "entry,epoch,node,inst,group,job,start_ns,end_ns,cpu,status,t0_ns\n");
    for (int h = 0; h < XW_MAXW; h++)
        for (int r = 0; r < T->nrec[h]; r++) {
            const xw_rec *x = &T->rec[h][r];
            const xw_entry_desc *e = &D->ent[x->entry];
            fprintf(f, "%d,%d,%s,%d,%d,%d,%lld,%lld,%d,%d,%lld\n", x->entry, x->epoch, D->nodes[e->node].name, e->inst,
                    e->group, e->job, (long long)x->st, (long long)x->en, x->cpu, x->status, (long long)T->t0);
        }
    fclose(f);
    return 0;
}
