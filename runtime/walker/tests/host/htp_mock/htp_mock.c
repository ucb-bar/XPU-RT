/* tests/host/htp_mock/htp_mock.c -- see htp.h */
#define _GNU_SOURCE
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include "htp.h"

uint64_t htp_dsp_ticks;
static _Atomic int g_busy;
static _Atomic long g_overlap, g_ranges, g_wakes;
static int g_inited;

double htp_now_ms(void)
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec * 1e3 + t.tv_nsec * 1e-6;
}
static void report(void)
{
    printf("MOCKHTP ranges=%ld overlap=%ld wait_release=%ld\n", (long)g_ranges, (long)g_overlap, (long)g_wakes);
}
int htp_init(int power_mode)
{
    if (g_inited++) { fprintf(stderr, "htp mock: htp_init called twice\n"); exit(4); }
    printf("MOCKINIT power_mode=%d\n", power_mode);
    atexit(report);
    return 0;
}
htp_graph *htp_load(const char *plan, const char *wb, const char *cb, const char *tag)
{
    if (!g_inited) { fprintf(stderr, "htp mock: htp_load before htp_init\n"); exit(4); }
    htp_graph *G = calloc(1, sizeof *G);
    mbpi_load_graph(&G->g, plan, wb, cb);
    snprintf(G->tag, sizeof G->tag, "%s", tag);
    const char *t = getenv("XW_MOCK_TAG");
    printf("MOCKLOAD %s tag=%s\n", tag, t ? t : "-");
    return G;
}
void htp_prepare(htp_graph *G)
{
    mbpi_prepare(&G->g, G->tag);
    G->oi = calloc((size_t)G->g.n_ops, sizeof *G->oi);
    for (int i = 0; i < G->g.n_ops; i++) G->oi[i].npu = 1;
}
size_t htp_tbytes(htp_graph *G, int id) { return (size_t)G->g.t[id].nelem * mbpi_esz(G->g.t[id].dtype); }
void htp_set_input(htp_graph *G, int i, const void *src) { memcpy(G->g.t[G->g.inputs[i]].data, src, htp_tbytes(G, G->g.inputs[i])); }
void htp_get_output(htp_graph *G, int i, void *dst) { memcpy(dst, G->g.t[G->g.outputs[i]].data, htp_tbytes(G, G->g.outputs[i])); }
void htp_enqueue_ops(htp_graph *G, int i0, int i1)
{
    if (atomic_fetch_add(&g_busy, 1)) atomic_fetch_add(&g_overlap, 1);
    const double t0 = htp_now_ms();
    mbpi_run_ops(&G->g, i0, i1);
    /* stretch each range a little so concurrent lanes would overlap if the walker did not serialise them */
    while (htp_now_ms() - t0 < 0.2) { }
    htp_dsp_ticks += (uint64_t)((htp_now_ms() - t0) * 19200.0);
    atomic_fetch_add(&g_ranges, 1);
    atomic_fetch_sub(&g_busy, 1);
}
void htp_finish(void) { }
void htp_wait_release(double t_ms)
{
    atomic_fetch_add(&g_wakes, 1);
    const double now = htp_now_ms();
    if (t_ms > now) {
        struct timespec d = {(time_t)((t_ms - now) / 1e3), (long)(((t_ms - now) - 1e3 * (long)((t_ms - now) / 1e3)) * 1e6)};
        nanosleep(&d, NULL);
    }
}
