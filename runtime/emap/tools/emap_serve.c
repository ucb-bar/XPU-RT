/* emap_serve.c: the emap engine (MiniMap port, CPU backend) served over stdin / stdout, for the Isaac hybrid runner's
 * map server with the map on the SpacemiT K3 (k3-rocky; host side: riskybird-sim scripts/loco_hybrid/map_server.py
 * --backend k3, session sims/loco_hybrid/board_k3). The patch is cut on the host from the fused state (as MiniMap.patch).
 *
 * Framing as runtime/gpu_mpc_ih/tools/gmpc_serve.c: request u32 magic 'ESR1', u32 seq, u32 op, u32 nbytes, payload;
 * reply u32 magic 'ESA1', u32 seq, u32 op, i32 status, u32 nbytes, payload. All little-endian.
 *   op 1 PIN    "c0,c1,.."  -> EMAP_CPUS (OpenMP thread t on the t-th CPU, placed by itself). Only as the first
 *                              request: the serve loop then moves to a new thread that places itself on c0 before
 *                              anything else (as emap_bench's body thread), so c0 may be an A100 CPU too
 *   op 2 OPEN   i32 n W H threads fill_r, f64 res, f32 fovy min_range max_range sensor_noise time_var init_var -> u32 handle
 *               (res as a double: the scroll is computed in double; a float32 0.04 moves the half-cell ties)
 *   op 3 UPDATE u32 h, f32 base[3] cam_t[3] cam_R[9] fallback, f32 depth[W*H]  -> f64 cx cy, i32 npts, f64 board ms
 *   op 6 STATE  u32 h                                                          -> f32 h[n*n] var[n*n], f64 cx cy
 *   op 5 CLOSE  u32 h
 * status 0 ok, -1 bad request. Per UPDATE one trace line on stderr (board CLOCK_MONOTONIC ms, CPU list), for
 * sims/loco_hybrid/tools/plot_loco_gantt.py:  K3LOCOTRACE svc=map pid=P st_ms=S en_ms=E cpus=C */
#define _GNU_SOURCE 1
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include "emap.h"
#include "../../k3_place.h"

#define MAGIC_REQ 0x31525345u   /* "ESR1" */
#define MAGIC_REP 0x31415345u   /* "ESA1" */
#define MAXH 16

static struct { emap *m; int n, W, H; double cx, cy; } M[MAXH];

static int rd(void *p, size_t n)
{
    for (size_t o = 0; o < n; ) {
        ssize_t r = read(0, (char *)p + o, n - o);
        if (r <= 0) return -1;
        o += (size_t)r;
    }
    return 0;
}
static void wr(const void *p, size_t n)
{
    for (size_t o = 0; o < n; ) {
        ssize_t r = write(1, (const char *)p + o, n - o);
        if (r <= 0) exit(3);
        o += (size_t)r;
    }
}
static void reply(uint32_t seq, uint32_t op, int32_t st, const void *p, uint32_t n)
{
    uint32_t h[5] = {MAGIC_REP, seq, op, (uint32_t)st, n};
    wr(h, sizeof h);
    if (n) wr(p, n);
}
static int handle(const char *b, uint32_t n, uint32_t *h)
{
    if (n < 4) return -1;
    memcpy(h, b, 4);
    return *h < MAXH && M[*h].m ? 0 : -1;
}

static char *buf, *out;
static size_t cap;

static uint32_t *pending;                    /* a header main already read (no PIN) */

__attribute__((noinline)) static int serve_loop(void)
{
    for (;;) {
        uint32_t hd[4];
        if (pending) { memcpy(hd, pending, sizeof hd); pending = NULL; }
        else if (rd(hd, sizeof hd)) return 0;
        if (hd[0] != MAGIC_REQ) { fprintf(stderr, "emap_serve: bad magic %08x\n", hd[0]); return 2; }
        const uint32_t seq = hd[1], op = hd[2], n = hd[3];
        if (n + 1 > cap) { cap = n + 1; buf = realloc(buf, cap); out = realloc(out, cap); }
        if (n && rd(buf, n)) return 2;
        uint32_t h;
        if (op == 1) {                                          /* PIN: only first (main) */
            reply(seq, op, -1, NULL, 0);
        } else if (op == 2) {                                   /* OPEN */
            int32_t a[5];
            double res;
            float f[7];
            if (n != sizeof a + 8 + 4 * 6) { reply(seq, op, -1, NULL, 0); continue; }
            memcpy(a, buf, sizeof a); memcpy(&res, buf + sizeof a, 8); memcpy(f + 1, buf + sizeof a + 8, 4 * 6);
            for (h = 0; h < MAXH && M[h].m; h++) ;
            if (h == MAXH) { reply(seq, op, -1, NULL, 0); continue; }
            emap_cfg c;
            emap_cfg_default(&c);
            c.backend = EMAP_CPU; c.n = a[0]; c.W = a[1]; c.H = a[2]; c.threads = a[3]; c.fill_r = a[4];
            c.res = res; c.fovy_deg = f[1]; c.min_range = f[2]; c.max_range = f[3];
            c.sensor_noise = f[4]; c.time_var = f[5]; c.init_var = f[6];
            emap *m = emap_open(&c);
            if (!m) { reply(seq, op, -1, NULL, 0); continue; }
            M[h].m = m; M[h].n = a[0]; M[h].W = a[1]; M[h].H = a[2]; M[h].cx = M[h].cy = 0;
            fprintf(stderr, "emap_serve: open h=%u n=%d %dx%d threads=%d res=%g fovy=%g cpus=%s\n", h, a[0], a[1], a[2], a[3], res, f[1],
                    getenv("EMAP_CPUS") ? getenv("EMAP_CPUS") : "-");
            reply(seq, op, 0, &h, 4);
        } else if (op == 3) {                                   /* UPDATE */
            if (handle(buf, n, &h) || n != 4 + 4u * (16 + M[h].W * M[h].H)) { reply(seq, op, -1, NULL, 0); continue; }
            emap_pose p;
            const float *f = (const float *)(buf + 4);
            memcpy(p.base, f, 12); memcpy(p.cam_t, f + 3, 12); memcpy(p.cam_R, f + 6, 36); p.fallback = f[15];
            memcpy(emap_depth(M[h].m), f + 16, 4u * M[h].W * M[h].H);
            emap_out o;
            const double t0 = emap_now_ms();
            const int r = emap_update(M[h].m, &p, &o);
            const double ms = emap_now_ms() - t0;
            M[h].cx = o.cx; M[h].cy = o.cy;
            fprintf(stderr, "K3LOCOTRACE svc=map pid=%d st_ms=%.3f en_ms=%.3f cpus=%s\n", (int)getpid(), t0, t0 + ms,
                    getenv("EMAP_CPUS") ? getenv("EMAP_CPUS") : "-");
            char *q = out;
            memcpy(q, &o.cx, 8); memcpy(q + 8, &o.cy, 8); memcpy(q + 16, &o.npts, 4); memcpy(q + 20, &ms, 8);
            reply(seq, op, r, out, 28);
        } else if (op == 6) {                                   /* STATE */
            if (handle(buf, n, &h)) { reply(seq, op, -1, NULL, 0); continue; }
            const int nn = M[h].n * M[h].n;
            if (8u * nn + 16 > cap) { cap = 8u * nn + 16; buf = realloc(buf, cap); out = realloc(out, cap); }
            float *hh = (float *)out, *vv = hh + nn;
            const int r = emap_state(M[h].m, hh, vv);
            memcpy(vv + nn, &M[h].cx, 8); memcpy((char *)(vv + nn) + 8, &M[h].cy, 8);
            reply(seq, op, r, out, 8u * nn + 16);
        } else if (op == 5) {                                   /* CLOSE */
            if (handle(buf, n, &h)) { reply(seq, op, -1, NULL, 0); continue; }
            emap_close(M[h].m); M[h].m = NULL;
            reply(seq, op, 0, NULL, 0);
        } else {
            reply(seq, op, -1, NULL, 0);
        }
    }
}

static int place_cpu = -1, loop_rc;
static void *serve_thread(void *arg)        /* places itself first: no frame of the serve loop exists yet */
{
    (void)arg;
    if (k3_place_self(place_cpu)) { loop_rc = 4; return NULL; }
    loop_rc = serve_loop();
    return NULL;
}

int main(void)
{
    cap = 2u * 4 * 512 * 512 + 64; buf = malloc(cap); out = malloc(cap);
    fprintf(stderr, "emap_serve ready\n");
    uint32_t hd[4];
    if (rd(hd, sizeof hd)) return 0;
    if (hd[0] != MAGIC_REQ) return 2;
    if (hd[2] != 1) {                       /* no PIN: serve here, unplaced; push the first request back */
        static uint32_t first[4]; memcpy(first, hd, sizeof hd);
        pending = first;
        return serve_loop();
    }
    if (hd[3] && rd(buf, hd[3])) return 2;
    buf[hd[3]] = 0;
    setenv("EMAP_CPUS", buf, 1);
    place_cpu = k3_cpu_list_at(buf, 0);
    reply(hd[1], 1, 0, NULL, 0);
    pthread_attr_t at; pthread_attr_init(&at); pthread_attr_setstacksize(&at, 64u << 20);
    pthread_t th;
    if (pthread_create(&th, &at, serve_thread, NULL)) return 5;
    pthread_join(th, NULL);
    return loop_rc;
}
