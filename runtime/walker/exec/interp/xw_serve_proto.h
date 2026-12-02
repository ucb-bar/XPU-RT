/* xw_serve_proto.h -- the forest_dog board protocol (XPU-RT sims/forest_dog: harness/vip_board.py client,
 * board/vqserve.cpp server), for `mm --serve` of the plan-interpreter executor (xw_interp.c).
 *
 * Little endian on stdin / stdout. Startup: `MODEL k name in n t:dims.. out m t:dims..` lines, then `READY`. Request:
 * <IIII> magic 0x32525156, id, model (0xFFFFFFFF = ping), flags (bit 0: last of its group), then the model's inputs
 * as IEEE binary16 in order. Reply: <IIIfdd> magic, id, status, exec_ms, t_start_ms, t_end_ms (CLOCK_MONOTONIC), then
 * the outputs as binary16. stdout carries only the protocol (xws_take_stdout moves every other print to stderr). */
#ifndef XW_SERVE_PROTO_H
#define XW_SERVE_PROTO_H
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#define XWS_MAGIC 0x32525156u
#define XWS_MAXT 8

typedef struct {
    char name[64];
    int nd, d[6];
    int64_t n;
    float scale;                        /* applied to this input before the graph (e.g. a 0..255 image -> /255) */
} xws_tensor;

static int xws_pfd = 1;

static void xws_take_stdout(void)
{
    fflush(stdout);
    xws_pfd = dup(1);
    dup2(2, 1);
}

static void xws_die(const char *m, const char *a)
{
    fprintf(stderr, "k3mm serve: %s %s\n", m, a ? a : "");
    exit(2);
}

/* NAME:D0xD1x..[*SCALE] */
static void xws_parse_tensor(xws_tensor *t, const char *s)
{
    const char *c = strrchr(s, ':');
    if (!c || c == s || (size_t)(c - s) >= sizeof t->name) xws_die("bad tensor spec", s);
    memcpy(t->name, s, (size_t)(c - s));
    t->name[c - s] = 0;
    t->scale = 1.0f;
    t->nd = 0;
    t->n = 1;
    const char *p = c + 1;
    while (*p && *p != '*') {
        if (t->nd == 6) xws_die("too many dims", s);
        char *e;
        const long v = strtol(p, &e, 10);
        if (e == p || v <= 0) xws_die("bad dims", s);
        t->d[t->nd++] = (int)v;
        t->n *= v;
        p = *e == 'x' ? e + 1 : e;
    }
    if (*p == '*') t->scale = strtof(p + 1, NULL);
}

/* IEEE binary16 <-> binary32, round to nearest even (portable: no Zfh needed in this unit) */
static float xws_h2f1(uint16_t h)
{
    uint32_t s = (uint32_t)(h & 0x8000) << 16, e = (h >> 10) & 0x1f, m = h & 0x3ff, u;
    if (e == 0) {
        if (!m) u = s;
        else { e = 127 - 15 + 1; while (!(m & 0x400)) { m <<= 1; e--; } u = s | (e << 23) | ((m & 0x3ff) << 13); }
    } else if (e == 31) u = s | 0x7f800000u | (m << 13);
    else u = s | ((e + 127 - 15) << 23) | (m << 13);
    float f;
    memcpy(&f, &u, 4);
    return f;
}
static uint16_t xws_f2h1(float f)
{
    uint32_t u;
    memcpy(&u, &f, 4);
    const uint32_t s = (u >> 16) & 0x8000, m = u & 0x7fffff;
    const int32_t e = (int32_t)((u >> 23) & 0xff) - 127 + 15;
    if (((u >> 23) & 0xff) == 0xff) return (uint16_t)(s | 0x7c00 | (m ? 0x200 : 0));
    if (e >= 31) return (uint16_t)(s | 0x7c00);
    if (e <= 0) {
        if (e < -10) return (uint16_t)s;
        const uint32_t mm = m | 0x800000, sh = (uint32_t)(14 - e), rem = mm & ((1u << sh) - 1), half = 1u << (sh - 1);
        uint32_t hm = mm >> sh;
        if (rem > half || (rem == half && (hm & 1))) hm++;
        return (uint16_t)(s | hm);
    }
    const uint32_t hm = m >> 13, rem = m & 0x1fff;
    uint32_t r = s | ((uint32_t)e << 10) | hm;
    if (rem > 0x1000 || (rem == 0x1000 && (hm & 1))) r++;
    return (uint16_t)r;
}
static void xws_h2f(const uint16_t *a, float *b, int64_t n) { for (int64_t i = 0; i < n; i++) b[i] = xws_h2f1(a[i]); }
static void xws_f2h(const float *a, uint16_t *b, int64_t n) { for (int64_t i = 0; i < n; i++) b[i] = xws_f2h1(a[i]); }

static int xws_rd(void *p, size_t n)        /* 0 at EOF */
{
    uint8_t *b = p;
    while (n) {
        const ssize_t r = read(0, b, n);
        if (r <= 0) return 0;
        b += r;
        n -= (size_t)r;
    }
    return 1;
}
static void xws_wr(const void *p, size_t n)
{
    const uint8_t *b = p;
    while (n) {
        const ssize_t r = write(xws_pfd, b, n);
        if (r <= 0) xws_die("protocol write failed", NULL);
        b += r;
        n -= (size_t)r;
    }
}
static void xws_model_line(int k, const char *name, int nin, const xws_tensor *in, int nout, const xws_tensor *out)
{
    char l[4096];
    int n = snprintf(l, sizeof l, "MODEL %d %s in %d", k, name, nin);
    for (int s = 0; s < 2; s++) {
        const xws_tensor *t = s ? out : in;
        const int nt = s ? nout : nin;
        if (s) n += snprintf(l + n, sizeof l - n, " out %d", nt);
        for (int j = 0; j < nt; j++) {
            n += snprintf(l + n, sizeof l - n, " %s:", t[j].name);
            for (int d = 0; d < t[j].nd; d++) n += snprintf(l + n, sizeof l - n, "%s%d", d ? "x" : "", t[j].d[d]);
        }
    }
    n += snprintf(l + n, sizeof l - n, "\n");
    xws_wr(l, (size_t)n);
}
static void xws_reply(uint32_t id, uint32_t status, double t1_ms, double t2_ms, const uint16_t *out, int64_t n)
{
    const float ex = (float)(t2_ms - t1_ms);
    const uint32_t h3[3] = {XWS_MAGIC, id, status};
    xws_wr(h3, 12); xws_wr(&ex, 4); xws_wr(&t1_ms, 8); xws_wr(&t2_ms, 8);
    if (out && n) xws_wr(out, (size_t)n * 2);
}
#endif
