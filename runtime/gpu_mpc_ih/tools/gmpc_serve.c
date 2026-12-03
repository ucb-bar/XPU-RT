/* gmpc_serve.c: the loco-hybrid gmpc planner (gmpc_py_shim2.c's four calls) served over stdin / stdout, for the Isaac
 * hybrid runner's plan server with the planner on the SpacemiT K3 (k3-rocky; host side gmpc_k3_server.py in
 * riskybird-sim scripts/loco_hybrid, session sims/loco_hybrid/board_k3).
 *
 * Framing, all little-endian. Request: u32 magic 'GSR1', u32 seq, u32 op, u32 nbytes, payload. Reply: u32 magic
 * 'GSA1', u32 seq, u32 op, i32 status, u32 nbytes, payload. One process serves one plan server (one connection).
 *   op 1 PIN    payload: CPU list text "c0,c1,.."  -> sets GMPC_CPU_PIN for the next OPEN (thread i on the i-th CPU;
 *                         the calling thread is thread 0: X100 CPUs only for it, k3_place.h)
 *   op 2 OPEN   i32[7] N H hnode nd nsub map_n threads, f32[16] f (py_open2)          -> u32 handle
 *   op 3 PLAN   u32 h, f32 state[37], f32 patch[map_n^2], f32[6] cx cy vx wz heading t0, u32 seed, i32 nd,
 *               f32 nodes[(hnode+1)*12]                                                 -> f32 nodes, u0[12], info[4],
 *                                                                                         f64 plan_ms (board wall clock)
 *   op 4 SHIFT  u32 h, i32 k, f32 nodes[(hnode+1)*12]                                  -> f32 nodes
 *   op 5 CLOSE  u32 h                                                                   -> (empty)
 * status: py_plan's return (0 ok), -1 bad request. Diagnostics go to stderr, and per PLAN one trace line (board
 * CLOCK_MONOTONIC ms, the plan's t0, the server's CPU list), for sims/loco_hybrid/tools/plot_loco_gantt.py:
 *   K3LOCOTRACE svc=mpc pid=P st_ms=S en_ms=E t=T0 cpus=C cfg=N_H_D */
#define _GNU_SOURCE 1
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

void *py_open2(int N, int H, int hnode, int nd, int nsub, int map_n, int threads, const float *f);
void py_close(void *g);
int py_plan(void *g, const float *state, const float *patch, float cx, float cy, float vx, float wz, float heading, float t0,
            unsigned seed, int nd, float *nodes, float *u0, float *info);
void py_shift(void *g, float *nodes, int k);

#define MAGIC_REQ 0x31525347u   /* "GSR1" */
#define MAGIC_REP 0x31415347u   /* "GSA1" */
#define NSTATE 37
#define MAXH 16

static struct { void *g; int K, map_n, N, Hs; } H[MAXH];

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
static double now_ms(void)
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec * 1e3 + t.tv_nsec * 1e-6;
}
static int handle(const char *b, uint32_t n, uint32_t *h)
{
    if (n < 4) return -1;
    memcpy(h, b, 4);
    return *h < MAXH && H[*h].g ? 0 : -1;
}

int main(void)
{
    char *buf = NULL, *out = NULL;
    size_t cap = 0;
    fprintf(stderr, "gmpc_serve ready\n");
    for (;;) {
        uint32_t hd[4];
        if (rd(hd, sizeof hd)) return 0;                /* client closed */
        if (hd[0] != MAGIC_REQ) { fprintf(stderr, "gmpc_serve: bad magic %08x\n", hd[0]); return 2; }
        const uint32_t seq = hd[1], op = hd[2], n = hd[3];
        if (n + 64 > cap) { cap = n + 65536; buf = realloc(buf, cap); out = realloc(out, cap); }
        if (n && rd(buf, n)) return 2;
        uint32_t h;
        if (op == 1) {                                  /* PIN */
            buf[n] = 0;
            setenv("GMPC_CPU_PIN", buf, 1);
            reply(seq, op, 0, NULL, 0);
        } else if (op == 2) {                           /* OPEN */
            int32_t a[7];
            float f[16];
            if (n != sizeof a + sizeof f) { reply(seq, op, -1, NULL, 0); continue; }
            memcpy(a, buf, sizeof a); memcpy(f, buf + sizeof a, sizeof f);
            for (h = 0; h < MAXH && H[h].g; h++) ;
            void *g = h < MAXH ? py_open2(a[0], a[1], a[2], a[3], a[4], a[5], a[6], f) : NULL;
            if (!g) { reply(seq, op, -1, NULL, 0); continue; }
            H[h].g = g; H[h].K = (a[2] + 1) * 12; H[h].map_n = a[5]; H[h].N = a[0]; H[h].Hs = a[1];
            fprintf(stderr, "gmpc_serve: open h=%u N=%d H=%d hnode=%d nd=%d nsub=%d map_n=%d threads=%d pin=%s\n", h, a[0], a[1], a[2],
                    a[3], a[4], a[5], a[6], getenv("GMPC_CPU_PIN") ? getenv("GMPC_CPU_PIN") : "-");
            reply(seq, op, 0, &h, 4);
        } else if (op == 3) {                           /* PLAN */
            if (handle(buf, n, &h)) { reply(seq, op, -1, NULL, 0); continue; }
            const int K = H[h].K, P = H[h].map_n * H[h].map_n;
            if (n != 4 + 4u * (NSTATE + P + 6 + 2 + K)) { reply(seq, op, -1, NULL, 0); continue; }
            const float *st = (const float *)(buf + 4), *patch = st + NSTATE, *c = patch + P;
            uint32_t seed; int32_t nd;
            memcpy(&seed, c + 6, 4); memcpy(&nd, c + 7, 4);
            float *nodes = (float *)out, *u0 = nodes + K, *info = u0 + 12;
            memcpy(nodes, c + 8, 4u * K);
            memset(u0, 0, 16 * 4);
            const double t0 = now_ms();
            const int r = py_plan(H[h].g, st, patch, c[0], c[1], c[2], c[3], c[4], c[5], seed, nd, nodes, u0, info);
            const double ms = now_ms() - t0;
            memcpy(info + 4, &ms, 8);
            const char *pin = getenv("GMPC_CPU_PIN");
            fprintf(stderr, "K3LOCOTRACE svc=mpc pid=%d st_ms=%.3f en_ms=%.3f t=%.3f cpus=%s cfg=N%d_H%d_D%d\n", (int)getpid(), t0, t0 + ms, c[5],
                    pin ? pin : "-", H[h].N, H[h].Hs, nd);
            reply(seq, op, r, out, 4u * (K + 16) + 8);
        } else if (op == 4) {                           /* SHIFT */
            if (handle(buf, n, &h) || n != 8 + 4u * H[h].K) { reply(seq, op, -1, NULL, 0); continue; }
            int32_t k;
            memcpy(&k, buf + 4, 4);
            memcpy(out, buf + 8, 4u * H[h].K);
            py_shift(H[h].g, (float *)out, k);
            reply(seq, op, 0, out, 4u * H[h].K);
        } else if (op == 5) {                           /* CLOSE */
            if (handle(buf, n, &h)) { reply(seq, op, -1, NULL, 0); continue; }
            py_close(H[h].g); H[h].g = NULL;
            reply(seq, op, 0, NULL, 0);
        } else {
            reply(seq, op, -1, NULL, 0);
        }
    }
}
