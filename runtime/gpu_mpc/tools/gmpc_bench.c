/* gmpc_bench: latency of gmpc plans, and the validation dump.
 *   gmpc_bench [--model full|srbd] [--backend gpu|cpu|split] [--N 256,1024] [--H 8,16] [--nd 1,2] [--nsub 1] [--hn 4]
 *              [--iters 50] [--warm 5] [--period MS (0 = back-to-back)] [--wait 0|1|2] [--threads 4] [--terrain flat|rough]
 *              [--jlim 0|1 (joint limits, default 1)] [--costv1 0|1 (round-1 reward)] [--wclr W (its clearance weight)] [--wtau W] [--wpos W] (energy cost) [--gaitdyn 1] (gait parameters per plan on the GPU) [--penmax M] [--slopemax S] (contact lip fix, 0 = off) [--jrange lo0,hi0,lo1,hi1,lo2,hi2] [--in IN.bin --out OUT.bin]  (validation: one plan from a dumped input, writes nodes / rewards / samples / traj)
 *              vq-concurrent: [--trace FILE] (per measured plan: release / start / end CLOCK_MONOTONIC ns, wall, dev, pre ms)
 *              [--prewarm LEAD_MS] (periodic: a tiny plan on a second handle LEAD_MS before each release)
 *              [--keepwarm MS] (periodic: a tiny plan every MS ms while waiting for the release) [--pin CPU] [--fifo PRIO]
 * One line per configuration: GMPC key=value ... (wall = gmpc_plan wall time; dev = first kernel start -> last kernel end).
 * Input file (float32): FULL: state 37 | nodes (hn+1)x12 | cx cy vx wz heading t0 | seed (as u32) | patch n x n;
 *   SRBD: state 13 | nodes | vx vy wz heading zref t0 | seed | contact H x 4 | feet H x 12. */
#define _GNU_SOURCE
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <sched.h>
#include <pthread.h>
#include "gmpc.h"
#include "gmpc_idx.h"
#include "../../k3_place.h"


/* standing Go1 (MuJoCo, planner model, settled 1 s at the home targets) */
static const float STAND[37] = {-0.0083f, 0.0f, 0.2541f, 1.0f, 0.0f, 0.0f, 0.0f, 0.1f, 0.9f, -1.8f, -0.1f, 0.9f, -1.8f, 0.1f, 0.9f, -1.8f,
                                -0.1f, 0.9f, -1.8f};

static int cmpd(const void *a, const void *b) { double x = *(const double *)a, y = *(const double *)b; return x < y ? -1 : x > y; }
static int parse_list(const char *s, int *v) { int n = 0; while (*s) { v[n++] = atoi(s); while (*s && *s != ',') s++; if (*s) s++; } return n; }
static double now_ms(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec * 1e3 + t.tv_nsec * 1e-6; }

static float *readf(const char *fn, size_t *n)
{
    FILE *f = fopen(fn, "rb");
    if (!f) { perror(fn); exit(1); }
    fseek(f, 0, SEEK_END); long b = ftell(f); fseek(f, 0, SEEK_SET);
    float *p = malloc(b);
    if (fread(p, 1, b, f) != (size_t)b) exit(1);
    fclose(f); *n = b / 4;
    return p;
}

__attribute__((noinline)) static int bench_main(int argc, char **argv)
{
    int model = GMPC_FULL, backend = GMPC_GPU, Ns[32] = {1024}, nN = 1, Hs[32] = {16}, nH = 1, Ds[32] = {2}, nD = 1;
    int nsub = -1, hn = 4, iters = 50, warm = 5, wait = 3, threads = 4, rough = 0;
    double period = 0;
    const char *fin = NULL, *fout = NULL, *ftrace = NULL;
    double prewarm = 0, keepwarm = 0, cpuwake = 0;
    int pin = -1, fifo = 0;
    int probe = 0, jlim = 1, costv1 = 0;
    float wclr = 400, penmax = 0, slopemax = 0, wtau = 0, wpos = 0, gaitdyn = 0, jr[6];
    int have_jr = 0;
    for (int i = 1; i < argc; i++) {
        const char *a = argv[i], *v = i + 1 < argc ? argv[i + 1] : "";
        if (!strcmp(a, "--model")) { model = !strcmp(v, "srbd") ? GMPC_SRBD : GMPC_FULL; i++; }
        else if (!strcmp(a, "--backend")) { backend = !strcmp(v, "cpu") ? GMPC_CPU : (!strcmp(v, "split") ? GMPC_SPLIT : GMPC_GPU); i++; }
        else if (!strcmp(a, "--N")) { nN = parse_list(v, Ns); i++; }
        else if (!strcmp(a, "--H")) { nH = parse_list(v, Hs); i++; }
        else if (!strcmp(a, "--nd")) { nD = parse_list(v, Ds); i++; }
        else if (!strcmp(a, "--nsub")) { nsub = atoi(v); i++; }
        else if (!strcmp(a, "--hn")) { hn = atoi(v); i++; }
        else if (!strcmp(a, "--iters")) { iters = atoi(v); i++; }
        else if (!strcmp(a, "--warm")) { warm = atoi(v); i++; }
        else if (!strcmp(a, "--period")) { period = !strcmp(v, "auto") ? -1 : atof(v); i++; }
        else if (!strcmp(a, "--wait")) { wait = atoi(v); i++; }
        else if (!strcmp(a, "--threads")) { threads = atoi(v); i++; }
        else if (!strcmp(a, "--terrain")) { rough = !strcmp(v, "rough"); i++; }
        else if (!strcmp(a, "--in")) { fin = v; i++; }
        else if (!strcmp(a, "--probe")) probe = 1;
        else if (!strcmp(a, "--jlim")) { jlim = atoi(v); i++; }
        else if (!strcmp(a, "--costv1")) { costv1 = atoi(v); i++; }
        else if (!strcmp(a, "--wclr")) { wclr = atof(v); i++; }
        else if (!strcmp(a, "--wtau")) { wtau = atof(v); i++; }
        else if (!strcmp(a, "--wpos")) { wpos = atof(v); i++; }
        else if (!strcmp(a, "--gaitdyn")) { gaitdyn = atof(v); i++; }
        else if (!strcmp(a, "--penmax")) { penmax = atof(v); i++; }
        else if (!strcmp(a, "--jrange")) { have_jr = sscanf(v, "%f,%f,%f,%f,%f,%f", jr, jr + 1, jr + 2, jr + 3, jr + 4, jr + 5) == 6; i++; }
        else if (!strcmp(a, "--slopemax")) { slopemax = atof(v); i++; }
        else if (!strcmp(a, "--out")) { fout = v; i++; }
        else if (!strcmp(a, "--trace")) { ftrace = v; i++; }
        else if (!strcmp(a, "--prewarm")) { prewarm = atof(v); i++; }
        else if (!strcmp(a, "--keepwarm")) { keepwarm = atof(v); i++; }
        else if (!strcmp(a, "--cpuwake")) { cpuwake = atof(v); i++; }
        else if (!strcmp(a, "--pin")) { pin = atoi(v); i++; }
        else if (!strcmp(a, "--fifo")) { fifo = atoi(v); i++; }
        else { fprintf(stderr, "unknown %s\n", a); return 2; }
    }
    for (int iN = 0; iN < nN; iN++)
        for (int iH = 0; iH < nH; iH++) {
            gmpc_cfg c;
            gmpc_default_cfg(&c, model);
            c.backend = backend; c.nsample = Ns[iN]; c.horizon = Hs[iH]; c.hnode = hn; c.wait_mode = wait; c.cpu_threads = threads;
            if (nsub > 0) c.nsub = nsub;
            c.params[GP_JLIM] = (float)jlim;
            c.params[GP_COSTV1] = (float)costv1;
            c.params[GP_WCLR] = wclr; c.params[GP_PENMAX] = penmax; c.params[GP_SLOPEMAX] = slopemax;
            c.params[GP_WTAU] = wtau; c.params[GP_WPOS] = wpos; c.params[GP_GAITDYN] = gaitdyn;
            for (const char *ps = getenv("GMPC_P"); ps && *ps; ) {      /* idle-opt: GMPC_P="idx=v,..." as the walker */
                int ix = atoi(ps); const char *eq = strchr(ps, '=');
                if (!eq) break;
                if (ix >= 0 && ix < GMPC_NP) c.params[ix] = (float)atof(eq + 1);
                ps = strchr(eq, ','); if (ps) ps++; else break;
            }
            if (have_jr) for (int k = 0; k < 6; k++) c.params[GP_JLO0 + k] = jr[k];
            int maxd = 0;
            for (int d = 0; d < nD; d++) if (Ds[d] > maxd) maxd = Ds[d];
            c.ndiffuse = maxd;
            if (probe) { gmpc_gpu_probe(&c); continue; }
            double to = now_ms();
            gmpc *g = gmpc_open(&c);
            if (!g) { printf("GMPC_FAIL open N=%d H=%d\n", c.nsample, c.horizon); return 3; }
            double open_ms = now_ms() - to;
            (void)pin;                                         /* placed before bench_main (main below) */
            if (fifo > 0) { struct sched_param sp = {.sched_priority = fifo}; if (sched_setscheduler(0, SCHED_FIFO, &sp)) perror("fifo"); }
            gmpc *gw = NULL;                                   /* vq-concurrent: warm handle (tiny plan) */
            float wnodes[(GMPC_MAXHN + 1) * 12], wu0[12];
            if ((prewarm > 0 || keepwarm > 0) && !probe && !fin) {
                gmpc_cfg cw = c;
                if (cw.backend == GMPC_SPLIT) cw.backend = GMPC_GPU;      /* idle-opt: the split plan's GPU kept warm */
                cw.nsample = 32; cw.horizon = 8; cw.ndiffuse = 1;
                gw = gmpc_open(&cw);
                if (!gw) { printf("GMPC_FAIL warm open\n"); return 3; }
            }
            int K = hn + 1, n = c.map_n, H = c.horizon;
            float state[37], nodes[(GMPC_MAXHN + 1) * 12], nodes0[(GMPC_MAXHN + 1) * 12], u0[12];
            float *patch = calloc((size_t)n * n, 4), *con = calloc((size_t)H * 4, 4), *feet = calloc((size_t)H * 12, 4);
            float *traj = calloc((size_t)H * 37, 4);
            gmpc_input in;
            memset(&in, 0, sizeof in);
            in.vx = 0.5f; in.heading = 0; in.seed = 1;
            if (model == GMPC_FULL) {
                memcpy(state, STAND, sizeof state);
                for (int j = 0; j < 12; j++) {               /* nodes: the home pose in action space */
                    float lo = c.params[GP_JLO0 + 2 * (j % 3)], hi = c.params[GP_JHI0 + 2 * (j % 3)];
                    float a = 2 * (STAND[7 + j] - lo) / (hi - lo) - 1;
                    for (int k = 0; k < K; k++) nodes0[k * 12 + j] = a;
                }
                if (rough) { srand(1); for (int i = 0; i < n * n; i++) patch[i] = 0.06f * (float)(rand() % 1000) / 1000; }
                in.patch = patch;
            } else {
                float s[13] = {0, 0, 0.28f, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0};
                memcpy(state, s, sizeof s);
                static const float fx[4] = {0.188f, 0.188f, -0.188f, -0.188f}, fy[4] = {-0.13f, 0.13f, -0.13f, 0.13f};
                for (int k = 0; k < H; k++)
                    for (int l = 0; l < 4; l++) {
                        float ph = fmodf((k + 1) * 0.02f * 2.0f - (l == 1 || l == 2 ? 0.5f : 0.0f) + 2.0f, 1.0f);
                        con[4 * k + l] = ph < 0.55f;
                        feet[12 * k + 3 * l] = fx[l] + 0.5f * 0.02f * k; feet[12 * k + 3 * l + 1] = fy[l]; feet[12 * k + 3 * l + 2] = 0;
                    }
                for (int k = 0; k < K; k++) for (int j = 0; j < 12; j++) nodes0[k * 12 + j] = j % 3 == 2 ? 12.743448f * 9.81f / 2 : 0;
                in.contact = con; in.feet = feet; in.zref = 0.28f;
            }
            in.state = state;
            if (fin) {                                         /* validation: one plan from a dumped input */
                size_t nf;
                float *b = readf(fin, &nf), *p = b;
                int ns = model == GMPC_FULL ? 37 : 13;
                memcpy(state, p, ns * 4); p += ns;
                memcpy(nodes, p, K * 48); p += K * 12;
                if (model == GMPC_FULL) { in.cx = p[0]; in.cy = p[1]; in.vx = p[2]; in.wz = p[3]; in.heading = p[4]; in.t0 = p[5]; p += 6; }
                else { in.vx = p[0]; in.vy = p[1]; in.wz = p[2]; in.heading = p[3]; in.zref = p[4]; in.t0 = p[5]; p += 6; }
                memcpy(&in.seed, p, 4); p += 1;
                if (model == GMPC_FULL) { memcpy(patch, p, (size_t)n * n * 4); }
                else { memcpy(con, p, (size_t)H * 16); p += H * 4; memcpy(feet, p, (size_t)H * 48); }
                in.ndiffuse = Ds[0];
                gmpc_output o = {nodes, u0, traj, 0, 0, 0, 0, 0, 0, 0};
                gmpc_plan(g, &in, &o);
                size_t N1 = c.nsample + 1;
                float *rew = malloc(N1 * 4), *Ys = malloc(N1 * K * 48);
                gmpc_last_samples(g, rew, Ys);
                FILE *f = fopen(fout, "wb");
                fwrite(nodes, 4, K * 12, f); fwrite(rew, 4, N1, f); fwrite(Ys, 4, N1 * K * 12, f); fwrite(traj, 4, (size_t)H * ns, f);
                fwrite(&o.rew_mean, 4, 1, f); fwrite(u0, 4, 12, f);
                fclose(f);
                printf("GMPC_CHECK wrote %s wall_ms=%.3f dev_ms=%.3f rew_mean=%.6f\n", fout, o.t_wall_ms, o.t_dev_ms, o.rew_mean);
                gmpc_close(g);
                return 0;
            }
            double lastmed = 1e9;
            for (int d = 0; d < nD; d++) for (int pm = 0; pm < 3; pm++) {
                double per = period >= 0 ? (pm ? -1 : period) : (pm == 0 ? 0 : (pm == 1 ? 20 : 10));
                if (per < 0) break;
                if (period < 0 && pm > 0 && !(lastmed < 0.9 * per)) continue;
                double *tw = malloc(sizeof(double) * iters), *td = malloc(sizeof(double) * iters), *te = malloc(sizeof(double) * iters), *tp = malloc(sizeof(double) * iters), *tt = malloc(sizeof(double) * iters), tn = now_ms();
                float rm = 0;
                double *trel = calloc(iters + 1, 8), *tst = calloc(iters + 1, 8), *ten = calloc(iters + 1, 8);
                long nwarm = 0;
                double tlast = now_ms();
                gmpc_input win = in;
                for (int it = -warm; it < iters; it++) {
                    if (per > 0) {
                        tn += per;
                        struct timespec ts; double t = tn;
                        if (gw && keepwarm > 0)             /* tiny plans every keepwarm ms, none in the last ms before the release */
                            for (double tk = tlast + keepwarm; tk < tn - (cpuwake > 1.0 ? cpuwake : 1.0); tk += keepwarm) {
                                ts.tv_sec = (time_t)(tk / 1e3); ts.tv_nsec = (long)((tk - ts.tv_sec * 1e3) * 1e6);
                                clock_nanosleep(CLOCK_MONOTONIC, TIMER_ABSTIME, &ts, NULL);
                                memcpy(wnodes, nodes0, K * 48);
                                gmpc_output ow = {wnodes, wu0, NULL, 0, 0, 0, 0, 0, 0, 0};
                                win.ndiffuse = 1; gmpc_plan(gw, &win, &ow); nwarm++;
                            }
                        if (gw && prewarm > 0 && tn - prewarm > now_ms()) {
                            double tk = tn - prewarm;
                            ts.tv_sec = (time_t)(tk / 1e3); ts.tv_nsec = (long)((tk - ts.tv_sec * 1e3) * 1e6);
                            clock_nanosleep(CLOCK_MONOTONIC, TIMER_ABSTIME, &ts, NULL);
                            memcpy(wnodes, nodes0, K * 48);
                            gmpc_output ow = {wnodes, wu0, NULL, 0, 0, 0, 0, 0, 0, 0};
                            win.ndiffuse = 1; gmpc_plan(gw, &win, &ow); nwarm++;
                        }
                        if (cpuwake > 0 && tn - cpuwake > now_ms()) {     /* idle-opt: wake the CPU team cpuwake ms ahead */
                            double tk = tn - cpuwake;
                            ts.tv_sec = (time_t)(tk / 1e3); ts.tv_nsec = (long)((tk - ts.tv_sec * 1e3) * 1e6);
                            clock_nanosleep(CLOCK_MONOTONIC, TIMER_ABSTIME, &ts, NULL);
                            gmpc_prewake(g);
                        }
                        ts.tv_sec = (time_t)(t / 1e3); ts.tv_nsec = (long)((t - ts.tv_sec * 1e3) * 1e6);
                        clock_nanosleep(CLOCK_MONOTONIC, TIMER_ABSTIME, &ts, NULL);
                    }
                    const double t_s = now_ms();
                    memcpy(nodes, nodes0, K * 48);
                    in.ndiffuse = Ds[d]; in.seed = 1000 + it;
                    gmpc_output o = {nodes, u0, NULL, 0, 0, 0, 0, 0, 0, 0};
                    if (gmpc_plan(g, &in, &o)) { printf("GMPC_FAIL plan\n"); return 4; }
                    tlast = now_ms();
                    if (it >= 0) { tw[it] = o.t_wall_ms; td[it] = o.t_dev_ms; te[it] = o.t_enq_ms; tp[it] = o.t_pre_ms; tt[it] = o.t_tail_ms;
                                   trel[it] = per > 0 ? tn : t_s; tst[it] = t_s; ten[it] = tlast; }
                    rm = o.rew_mean;
                }
                if (getenv("GMPC_DUMP")) {                     /* idle-opt: last plan's nodes + u0 (split-invariance check) */
                    FILE *fd = fopen(getenv("GMPC_DUMP"), "ab");
                    if (fd) { fwrite(nodes, 4, K * 12, fd); fwrite(u0, 4, 12, fd); fclose(fd); }
                }
                if (ftrace) {                                  /* vq-concurrent: per-plan trace (before the sorts) */
                    FILE *ft = fopen(ftrace, "a");
                    fprintf(ft, "# model=%s be=%s N=%d H=%d nd=%d nsub=%d period=%.3f prewarm=%.3f keepwarm=%.3f pin=%d fifo=%d\n",
                            model == GMPC_FULL ? "full" : "srbd", backend == GMPC_CPU ? "cpu" : (backend == GMPC_SPLIT ? "split" : "gpu"), c.nsample, H, Ds[d], c.nsub, per,
                            prewarm, keepwarm, pin, fifo);
                    for (int k = 0; k < iters; k++)
                        fprintf(ft, "%d %.0f %.0f %.0f %.4f %.4f %.4f %.4f\n", k, trel[k] * 1e6, tst[k] * 1e6, ten[k] * 1e6, tw[k], td[k], tp[k], te[k]);
                    fclose(ft);
                }
                free(trel); free(tst); free(ten);
                if (nwarm) printf("GMPC_WARM plans=%ld\n", nwarm);
                qsort(tw, iters, sizeof(double), cmpd); qsort(td, iters, sizeof(double), cmpd); qsort(te, iters, sizeof(double), cmpd); qsort(tp, iters, sizeof(double), cmpd); qsort(tt, iters, sizeof(double), cmpd);
                double steps = (double)Ds[d] * (c.nsample + 1) * H;       /* sample-ticks per plan */
                double fl = steps * gmpc_tick_flops(&c);
                double med = tw[iters / 2];
                printf("GMPC_PCT N=%d nd=%d mode=%s wall_p50=%.3f wall_p99=%.3f wall_max=%.3f\n", c.nsample, Ds[d], per > 0 ? "periodic" : "b2b",
                       med, tw[(int)(iters * 0.99) < iters ? (int)(iters * 0.99) : iters - 1], tw[iters - 1]);
                printf("GMPC model=%s be=%s jlim=%d costv1=%d wclr=%g penmax=%g slopemax=%g jr=%s N=%d H=%d nd=%d nsub=%d hn=%d mode=%s period=%.1f wait=%d thr=%d wall_med=%.3f wall_p10=%.3f wall_p90=%.3f wall_max=%.3f dev_med=%.3f enq_med=%.3f pre_med=%.3f tail_med=%.3f rollouts_per_s=%.0f ticks_per_s=%.0f gflops=%.1f open_ms=%.0f rew=%.5f\n",
                       model == GMPC_FULL ? "full" : "srbd", backend == GMPC_CPU ? "cpu" : (backend == GMPC_SPLIT ? "split" : "gpu"), jlim, costv1, wclr, penmax, slopemax, have_jr ? "custom" : "default", c.nsample, H, Ds[d], c.nsub, hn,
                       per > 0 ? "periodic" : "b2b", per, wait, threads, med, tw[iters / 10], tw[iters * 9 / 10], tw[iters - 1], td[iters / 2], te[iters / 2], tp[iters / 2], tt[iters / 2],
                       Ds[d] * (c.nsample + 1) / (med * 1e-3), steps / (med * 1e-3), fl / (med * 1e-3) * 1e-9, open_ms, rm);
                fflush(stdout);
                if (pm == 0) lastmed = med;
                free(tw); free(td); free(te); free(tp); free(tt);
            }
            free(patch); free(con); free(feet); free(traj);
            if (gw) gmpc_close(gw);
            gmpc_close(g);
        }
    return 0;
}

/* --pin CPU (k3-rocky): the bench body runs on a thread that places itself on CPU first (k3_place.h), so it can be an
 * A100 CPU of the K3 (the thread registers its own TID); main only parses --pin, stays where it is and joins. */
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
    int cpu = -1;
    for (int i = 1; i + 1 < argc; i++) if (!strcmp(argv[i], "--pin")) cpu = atoi(argv[i + 1]);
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
