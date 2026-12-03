/* xw_synth_main.c -- hosted driver of the walker core with the synth executor (no plan interpreter):
 *   xwsynth_host MODELS.txt TABLE.txt[,TABLE2.txt...] OUTPREFIX [--platform k3|flat] [--shed 0|1] [--defer 0|1] [--event NODE,...] [--event-deadline-ms MS]
 *                [--mode-epochs E --mode-seq M:N,...]
 *                [--shed-class NODE:CLASS,...]
 * MODELS.txt: lines `model NAME synth 0 0 NUNITS WORK` (the plan interpreter's models file form) or `model NAME spin 0 0
 * NUNITS US` (US microseconds of wall time per unit). Writes OUTPREFIX.<i>.csv.
 * Shedding stays off by default here (a test driver); the synth executor has no shed-class opinion. */
#include "xw.h"
#include "xw_exec_synth.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static const char *g_out;
static void done(void *c, int t, const xw_table *T)
{
    (void)c;
    char p[600];
    snprintf(p, sizeof p, "%s.%d.csv", g_out, t);
    xw_trace_write_csv(T, p, "xw");
}

int main(int argc, char **argv)
{
    if (argc < 4) { fprintf(stderr, "usage: %s MODELS TABLES OUT [--platform k3|flat] [--shed 0|1] [--shed-class NODE:CLASS,...]\n", argv[0]); return 2; }
    setvbuf(stdout, NULL, _IOLBF, 0);
    static xw_synth S;
    xw_synth_init(&S);
    FILE *f = fopen(argv[1], "r");
    if (!f) { perror(argv[1]); return 2; }
    char line[512];
    while (fgets(line, sizeof line, f)) {
        char nm[32];
        int a, b, n, w;
        if (sscanf(line, "model %31s synth %d %d %d %d", nm, &a, &b, &n, &w) == 5) xw_synth_add(&S, strdup(nm), n, w);
        else if (sscanf(line, "model %31s spin %d %d %d %d", nm, &a, &b, &n, &w) == 5) xw_synth_add_spin(&S, strdup(nm), n, w);
    }
    fclose(f);
    g_out = argv[3];
    xw_platform pf;
    xw_config cfg;
    xw_config_default(&cfg);
    int flat = 0;
    const char *mseq_s = NULL;
    for (int i = 4; i + 1 < argc; i += 2) {
        if (!strcmp(argv[i], "--platform")) flat = !strcmp(argv[i + 1], "flat");
        if (!strcmp(argv[i], "--shed")) cfg.shed = atoi(argv[i + 1]);
        if (!strcmp(argv[i], "--defer")) cfg.defer = atoi(argv[i + 1]);
        if (!strcmp(argv[i], "--event")) cfg.event_nodes = argv[i + 1];
        if (!strcmp(argv[i], "--event-deadline-ms")) cfg.event_deadline_ns = (int64_t)(atof(argv[i + 1]) * 1e6);
        if (!strcmp(argv[i], "--shed-class")) cfg.shed_classes = argv[i + 1];
        if (!strcmp(argv[i], "--mode-epochs")) cfg.mode_epochs = atoi(argv[i + 1]);
        if (!strcmp(argv[i], "--mode-seq")) mseq_s = argv[i + 1];
    }
    if (cfg.mode_epochs > 0) {          /* a mode run (as the plan interpreter's --mode-epochs / --mode-seq M:N,...) */
        static int mseq[1 << 12];
        if (cfg.mode_epochs > (1 << 12)) return 2;
        for (int g = 0; g < cfg.mode_epochs; g++) mseq[g] = -1;
        int g = 0;
        for (const char *q = mseq_s; q && *q && g < cfg.mode_epochs;) {
            int md = atoi(q), cnt = 1;
            while (*q && *q != ':' && *q != ',') q++;
            if (*q == ':') { cnt = atoi(++q); while (*q && *q != ',') q++; }
            if (*q == ',') q++;
            for (int k = 0; k < cnt && g < cfg.mode_epochs; k++) mseq[g++] = md;
        }
        cfg.mode_seq = mseq_s ? mseq : NULL;
        cfg.mode_warm = 0;
    }
    if (flat) xw_platform_flat(&pf);
    else xw_platform_k3(&pf);
    xw_exec ex;
    xw_synth_exec(&S, &ex);
    xw_table *tabs[16];
    int nt = 0;
    char buf[4096];
    snprintf(buf, sizeof buf, "%s", argv[2]);
    for (char *s = strtok(buf, ","); s && nt < 16; s = strtok(NULL, ",")) {
        xw_table_desc *d = xw_table_read_text(s, "xw");
        if (!d || !(tabs[nt++] = xw_table_bind(d, &ex, &pf, &cfg))) return 2;
    }
    xw_hooks hk = {.table_done = done};
    return xw_run(tabs, nt, &ex, &pf, &cfg, &hk);
}
