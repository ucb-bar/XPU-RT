/* emap_bench: run the elevation map over a recorded frame file (scripts/record.py) and time each update.
 *   emap_bench FRAMES.bin --n N --res R [--backend cpu|gpu --threads T --iters K --period-ms P --fill-r F
 *              --map 0|1 --dump OUT.bin --every E --warm W]
 *              options (CPU): --vis 1 --vis-stride S --vis-step M --vis-max-len M --vis-skip M --vis-margin M --vis-var V
 *                             --fuse-mean 1 --fuse-k K --outlier K --outlier-var V
 * Timing: wall per update (host, from the pose to the outputs being readable), over K passes of the sequence (the
 * first W updates are warm-up). --period-ms P releases one update every P ms (sleep, then spin the last 2 ms).
 * Dump (first pass only, frames i % E == 0 and the last): per frame int32 idx, npts, float64 cx, cy, then n^2 float32
 * planes h, var, filled, fmax, cost. RESULT line: medians / percentiles in ms, stage medians (CPU: points, fuse, fill,
 * maps; GPU with EMAP_PROF=1: device times of the four kernels; else enqueue, wait). */
#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>
#include <pthread.h>
#include "emap.h"
#include "../../k3_place.h"

static const char *arg(int argc, char **argv, const char *k, const char *d)
{
    for (int i = 1; i + 1 < argc; i++) if (!strcmp(argv[i], k)) return argv[i + 1];
    return d;
}
static int cmpd(const void *a, const void *b) { double x = *(const double *)a, y = *(const double *)b; return x < y ? -1 : x > y; }
static double pct(double *v, int n, double q)
{
    if (n <= 0) return 0;
    double *t = malloc(sizeof(double) * n);
    memcpy(t, v, sizeof(double) * n);
    qsort(t, n, sizeof(double), cmpd);
    int k = (int)(q * (n - 1) + 0.5);
    double r = t[k];
    free(t);
    return r;
}

__attribute__((noinline)) static int bench_main(int argc, char **argv)
{
    if (argc < 2) { fprintf(stderr, "usage: emap_bench FRAMES.bin --n N --res R [...]\n"); return 2; }
    FILE *f = fopen(argv[1], "rb");
    if (!f) { perror(argv[1]); return 2; }
    char mg[4];
    int W, H, nf;
    float fovy;
    if (fread(mg, 1, 4, f) != 4 || memcmp(mg, "EMF1", 4) || fread(&W, 4, 1, f) != 1 || fread(&H, 4, 1, f) != 1 ||
        fread(&nf, 4, 1, f) != 1 || fread(&fovy, 4, 1, f) != 1) { fprintf(stderr, "bad frame file\n"); return 2; }
    float *hdr = malloc(sizeof(float) * 16 * (size_t)nf), *dep = malloc(sizeof(float) * (size_t)W * H * nf);
    for (int i = 0; i < nf; i++)
        if (fread(hdr + 16 * i, 4, 16, f) != 16 || fread(dep + (size_t)W * H * i, 4, (size_t)W * H, f) != (size_t)W * H) { fprintf(stderr, "short frame file\n"); return 2; }
    fclose(f);
    emap_cfg c;
    emap_cfg_default(&c);
    c.n = atoi(arg(argc, argv, "--n", "61"));
    c.res = atof(arg(argc, argv, "--res", "0.04"));
    c.W = W; c.H = H; c.fovy_deg = fovy;
    c.backend = !strcmp(arg(argc, argv, "--backend", "cpu"), "gpu") ? EMAP_GPU : EMAP_CPU;
    c.threads = atoi(arg(argc, argv, "--threads", "1"));
    c.fill_r = atoi(arg(argc, argv, "--fill-r", "6"));
    c.gpu_in_map = atoi(arg(argc, argv, "--map", "0"));
    c.vis = atoi(arg(argc, argv, "--vis", "0"));
    c.vis_stride = atoi(arg(argc, argv, "--vis-stride", "4"));
    c.vis_step = (float)atof(arg(argc, argv, "--vis-step", "0"));
    c.vis_max_len = (float)atof(arg(argc, argv, "--vis-max-len", "2.5"));
    c.vis_skip = (float)atof(arg(argc, argv, "--vis-skip", "0.10"));
    c.vis_margin = (float)atof(arg(argc, argv, "--vis-margin", "0.03"));
    c.vis_var = (float)atof(arg(argc, argv, "--vis-var", "0.1"));
    c.fuse_mean = atoi(arg(argc, argv, "--fuse-mean", "0"));
    c.fuse_k = (float)atof(arg(argc, argv, "--fuse-k", "0"));
    c.outlier = (float)atof(arg(argc, argv, "--outlier", "0"));
    c.outlier_var = (float)atof(arg(argc, argv, "--outlier-var", "0.1"));
    const int iters = atoi(arg(argc, argv, "--iters", "3")), every = atoi(arg(argc, argv, "--every", "5"));
    const int warm = atoi(arg(argc, argv, "--warm", "5"));
    const double period = atof(arg(argc, argv, "--period-ms", "0")), prew = atof(arg(argc, argv, "--prewarm-ms", "0"));
    const char *dump = arg(argc, argv, "--dump", NULL);
    double t0 = emap_now_ms();
    emap *m = emap_open(&c);
    if (!m) { fprintf(stderr, "emap_open failed\n"); return 1; }
    double topen = emap_now_ms() - t0;
    FILE *df = dump ? fopen(dump, "wb") : NULL;
    const size_t nn = (size_t)c.n * c.n;
    float *hs = malloc(4 * nn), *vs = malloc(4 * nn);
    const int tot = iters * nf;
    double *tw = calloc(tot + 1, sizeof(double)), *st[5], *tv = calloc(tot + 1, sizeof(double));
    long vrays = 0, vpen = 0;
    for (int k = 0; k < 5; k++) st[k] = calloc(tot + 1, sizeof(double));
    long npts = 0;
    int nt = 0;
    double rel = emap_now_ms();
    for (int it = 0; it < iters; it++)
        for (int i = 0; i < nf; i++) {
            if (period > 0) {
                rel += period;
                double now = emap_now_ms();
                if (prew > 0) {             /* wake the device prew ms before the release */
                    if (rel - prew - now > 2.0) usleep((useconds_t)((rel - prew - now - 2.0) * 1000));
                    while (emap_now_ms() < rel - prew) { }
                    emap_prewarm(m);
                    now = emap_now_ms();
                }
                if (rel - now > 2.0) usleep((useconds_t)((rel - now - 2.0) * 1000));
                while (emap_now_ms() < rel) { }
            }
            const float *h = hdr + 16 * i;
            emap_pose p;
            memcpy(p.base, h, 12); memcpy(p.cam_t, h + 3, 12); memcpy(p.cam_R, h + 6, 36); p.fallback = h[15];
            double a = emap_now_ms();
            memcpy(emap_depth(m), dep + (size_t)W * H * i, sizeof(float) * (size_t)W * H);
            double b = emap_now_ms();
            emap_out o;
            if (emap_update(m, &p, &o)) { fprintf(stderr, "update failed\n"); return 1; }
            double e = emap_now_ms();
            (void)a;
            if (it * nf + i >= warm) {
                tw[nt] = e - b;
                for (int k = 0; k < 5; k++) st[k][nt] = o.t_ms[k];
                tv[nt] = o.t_vis_ms;
                nt++;
            }
            if (o.npts > 0) npts += o.npts;
            vrays += o.vis_rays; vpen += o.vis_pen;
            if (df && it == 0 && (i % every == 0 || i == nf - 1)) {
                int hd[2] = {i, o.npts};
                double cc[2] = {o.cx, o.cy};
                emap_state(m, hs, vs);
                fwrite(hd, 4, 2, df); fwrite(cc, 8, 2, df);
                fwrite(hs, 4, nn, df); fwrite(vs, 4, nn, df);
                fwrite(o.filled, 4, nn, df); fwrite(o.fmax, 4, nn, df); fwrite(o.cost, 4, nn, df);
            }
        }
    if (df) fclose(df);
    printf("RESULT emap backend=%s threads=%d n=%d res=%.3f img=%dx%d pts=%ld fill_r=%d map=%d period=%.1f updates=%d "
"prewarm=%.1f wall_p50=%.3f p90=%.3f p99=%.3f max=%.3f stage_p50=%.3f,%.3f,%.3f,%.3f open_ms=%.1f "
           "vis=%d stride=%d mean=%d outlier=%.2f vis_p50=%.3f vis_p99=%.3f rays=%ld pen=%ld\n",
           c.backend == EMAP_GPU ? "gpu" : "cpu", c.threads, c.n, c.res, W, H, npts / (iters * nf), c.fill_r, c.gpu_in_map,
           period, nt, prew, pct(tw, nt, 0.5), pct(tw, nt, 0.9), pct(tw, nt, 0.99), pct(tw, nt, 1.0),
           pct(st[0], nt, 0.5), pct(st[1], nt, 0.5), pct(st[2], nt, 0.5), pct(st[3], nt, 0.5), topen,
           c.vis, c.vis_stride, c.fuse_mean, c.outlier, pct(tv, nt, 0.5), pct(tv, nt, 0.99), vrays / (iters * nf), vpen / (iters * nf));
#ifdef EMAP_NO_GPU
    { extern int emap_cpu_place_misses(void); if (getenv("EMAP_CPUS")) printf("EMAP_PLACE cpus=%s misses=%d\n", getenv("EMAP_CPUS"), emap_cpu_place_misses()); }
#endif
    emap_close(m);
    return 0;
}

/* EMAP_CPUS (k3-rocky): the bench body runs on a thread that first places itself on the list's first CPU (k3_place.h),
 * so OpenMP thread 0 can be an A100 CPU; main stays where it is and joins. */
typedef struct { int argc; char **argv; int cpu, rc; } bench_arg;
static void *bench_thread(void *a_)
{
    bench_arg *a = a_;
    if (k3_place_self(a->cpu)) { a->rc = 4; return NULL; }
    a->rc = bench_main(a->argc, a->argv);
    return NULL;
}
int main(int argc, char **argv)
{
    const int cpu = k3_cpu_list_at(getenv("EMAP_CPUS"), 0);
    if (cpu < 0) return bench_main(argc, argv);
    bench_arg a = {argc, argv, cpu, 0};
    pthread_attr_t at;
    pthread_attr_init(&at);
    pthread_attr_setstacksize(&at, 64u << 20);
    pthread_t th;
    if (pthread_create(&th, &at, bench_thread, &a)) { perror("pthread_create"); return 4; }
    pthread_join(th, NULL);
    return a.rc;
}
