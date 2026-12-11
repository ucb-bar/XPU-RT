/* gmpc_model.h: the rollout models of the gpu_mpc sampling-MPC engine, one source for every build.
 *   OpenCL C (Adreno): V = float, one work-item per SRBD sample, four work-items (one per leg) per full-order sample.
 *   C, GMPC_VEC: V = 4 x float (GCC vector extension -> NEON on the A78), four samples per vector.
 *   C, scalar: V = REAL (float or double; the double build is the reference validated against MuJoCo).
 * Models
 *   SRBD (rung A): single rigid body, 12 foot forces (world) as inputs, contact schedule + foot positions per tick from
 *     the host; semi-implicit Euler.
 *   Full order (rung B): Go1 floating base + 12 revolute joints (go1_params.h), articulated-body algorithm in body
 *     coordinates (Featherstone), PD position actuators with force limits and armature, actuator damping implicit
 *     (MuJoCo implicitfast), feet-only sphere contacts against a bilinear heightmap patch: penalty spring-damper normal
 *     force + regularised Coulomb friction, optionally linearly implicit with an effective mass (GP_MEFF). */
#ifndef GMPC_MODEL_H
#define GMPC_MODEL_H

/* ------------------------------------------------------------------ portability */
#if defined(GMPC_TRACE)
/* C++ symbolic trace (tools/gen/trace.cc): V records an expression graph, emitted as straight-line OpenCL */
#include "trace_sym.hpp"
typedef Sym V;
typedef double PT;
#define CONST static const
#define CP const
#define INL static inline
#define PRIV
#define GMEM const
#define VS(x) Sym(x)
#define VSEL(c, a, b) tsel((c), (a), (b))
#define VSQRT(x) tsqrt(x)
#define VMAX(a, b) tmax(a, b)
#define VMIN(a, b) tmin(a, b)
#define VFLOOR(x) tfloor(x)
#define VABS(x) tabs(x)
#define VLANES 1
#define UNR
#define PRM(i) tprm(i)
#define MAPT int
#elif defined(__OPENCL_VERSION__)
typedef float V;
typedef float PT;
#define CONST __constant
#define CP __constant
#ifdef NOAI
#define INL inline
#else
#define INL inline __attribute__((always_inline))
#endif
#define PRIV __private
#define GMEM __global const
#define VS(x) ((float)(x))
#define VSEL(c, a, b) ((c) ? (a) : (b))
#define VSQRT(x) sqrt(x)
#define VMAX(a, b) fmax(a, b)
#define VMIN(a, b) fmin(a, b)
#define VFLOOR(x) floor(x)
#define VABS(x) fabs(x)
#define VLANES 1
#ifdef NOUNR
#define UNR
#else
#define UNR _Pragma("unroll")
#endif
/* static parameters are compile-time literals (-DPRMV_<i>=...), per-plan ones read P[i] (the host defines both) */
#define PRM(i) PRM_(i)
#define PRM_(i) PRMV_##i
#define MAPT __read_only image2d_t
__constant sampler_t GM_SMP = CLK_NORMALIZED_COORDS_FALSE | CLK_ADDRESS_CLAMP_TO_EDGE | CLK_FILTER_NEAREST;
#else
#include <math.h>
#include <stdint.h>
#define CONST static const
#define CP const
#define INL static inline
#define PRIV
#define GMEM const
#define PRM(i) (P[i])
#define UNR
#define MAPT const float *     /* n x n x 8 interleaved: map A (4), map B (4); see hmap */
#ifdef GMPC_VEC
#ifndef GMPC_VL
#define GMPC_VL 4
#endif
#if GMPC_VL == 4
typedef float V __attribute__((vector_size(16)));
typedef int VI __attribute__((vector_size(16)));
#define VS(x) ((V){(float)(x), (float)(x), (float)(x), (float)(x)})
#elif GMPC_VL == 8 && defined(__riscv_vector) && defined(GMPC_RVVF)
/* k1-opt2 (GMPC_RVVF): V = a fixed-length RVV register type (riscv_rvv_vector_bits, GCC >= 14, -mrvv-vector-bits=zvl):
 * the same operators and expressions as the generic vector below, but lane selects, sqrt and floor are RVV
 * instructions on registers (no store / reload per call) and V arguments travel in vector registers. Eight samples
 * per vector, per-sample arithmetic unchanged. */
#include <riscv_vector.h>
typedef vfloat32m1_t V __attribute__((riscv_rvv_vector_bits(256)));
typedef vint32m1_t VI __attribute__((riscv_rvv_vector_bits(256)));
#define VS(x) ((V){(float)(x), (float)(x), (float)(x), (float)(x), (float)(x), (float)(x), (float)(x), (float)(x)})
#else
#if GMPC_VL == 8 && !defined(__aarch64__)
/* k1-envelope opt-in: eight samples per vector (one VLEN-256 RVV register); per-sample arithmetic unchanged */
typedef float V __attribute__((vector_size(32)));
typedef int VI __attribute__((vector_size(32)));
#define VS(x) ((V){(float)(x), (float)(x), (float)(x), (float)(x), (float)(x), (float)(x), (float)(x), (float)(x)})
#else
#error GMPC_VL must be 4 (or 8 on non-aarch64 builds)
#endif
#endif
typedef float PT;
#define VLANES GMPC_VL
#if defined(GMPC_RVVF) && defined(__riscv_vector)
INL V v_sel_rvv(VI c, V a, V b) { return __riscv_vmerge_vvm_f32m1(b, a, __riscv_vmsne_vx_i32m1_b32(c, 0, 8), 8); }
#define VSEL(c, a, b) v_sel_rvv((VI)(c), (V)(a), (V)(b))
#elif defined(__riscv_vector) && !defined(GMPC_RV_GENERIC_SEL)
/* k1-envelope: GCC 14.3 (SpacemiT toolchain v1.1.2, RVV) miscompiles the generic bitwise select below when an operand is a
 * negated float: (VI)c & (VI)(-x) becomes a masked INTEGER negate (vneg.v ..., v0.t) of the float bits, so VABS(-3.5)
 * = 1.25 and every rollout is wrong (found under qemu-riscv64 and in the disassembly). Lane select via vmerge instead:
 * the same result for comparison masks (all-ones / zero lanes). -DGMPC_RV_GENERIC_SEL restores the generic form. */
#include <riscv_vector.h>
static inline V v_sel_rvv(VI c, V a, V b)
{
    vbool32_t m = __riscv_vmsne_vx_i32m1_b32(__riscv_vle32_v_i32m1((const int *)&c, VLANES), 0, VLANES);
    vfloat32m1_t r = __riscv_vmerge_vvm_f32m1(__riscv_vle32_v_f32m1((const float *)&b, VLANES), __riscv_vle32_v_f32m1((const float *)&a, VLANES), m, VLANES);
    V o;
    __riscv_vse32_v_f32m1((float *)&o, r, VLANES);
    return o;
}
#define VSEL(c, a, b) v_sel_rvv((VI)(c), (V)(a), (V)(b))
#else
#define VSEL(c, a, b) ((V)(((VI)(c) & (VI)(a)) | (~(VI)(c) & (VI)(b))))
#endif
#if defined(__aarch64__)
#include <arm_neon.h>
#define VSQRT(x) ((V)vsqrtq_f32((float32x4_t)(x)))
#define VMAX(a, b) ((V)vmaxq_f32((float32x4_t)(a), (float32x4_t)(b)))
#define VMIN(a, b) ((V)vminq_f32((float32x4_t)(a), (float32x4_t)(b)))
#define VFLOOR(x) ((V)vrndmq_f32((float32x4_t)(x)))
#define VABS(x) ((V)vabsq_f32((float32x4_t)(x)))
#elif defined(GMPC_RVVF) && defined(__riscv_vector)
INL V v_sqrt(V x) { return __riscv_vfsqrt_v_f32m1(x, 8); }
INL V v_floor(V x)      /* as the k1-envelope v_floor below (bit-identical to floorf) */
{
    V tf = __builtin_convertvector(__builtin_convertvector(x, VI), V);
    V f = VSEL(tf > x, tf - VS(1), tf);
    V ax = VSEL(x < VS(0), -x, x);
    return VSEL((ax < VS(8388608.0f)) & (x != VS(0)), f, x);
}
#define VSQRT(x) v_sqrt(x)
#define VMAX(a, b) VSEL((a) > (b), a, b)
#define VMIN(a, b) VSEL((a) < (b), a, b)
#define VFLOOR(x) v_floor(x)
#define VABS(x) VSEL((x) < VS(0), -(x), x)
#elif defined(__riscv_vector) && !defined(GMPC_RV_LIBM)
/* k1-envelope (SpacemiT K1 X60, RVV 1.0): lane-wise sqrt and floor without four scalar libm calls per vector; both
 * bit-identical to sqrtf / floorf (vfsqrt is correctly rounded; floor via truncation, exact for |x| < 2^23, x itself
 * otherwise, for +-0, NaN and inf). -DGMPC_RV_LIBM keeps the generic per-lane libm path below. */
#include <riscv_vector.h>
INL V v_sqrt(V x)
{
    V r;
    __riscv_vse32_v_f32m1((float *)&r, __riscv_vfsqrt_v_f32m1(__riscv_vle32_v_f32m1((const float *)&x, VLANES), VLANES), VLANES);
    return r;
}
INL V v_floor(V x)
{
    V tf = __builtin_convertvector(__builtin_convertvector(x, VI), V);   /* trunc toward zero */
    V f = VSEL(tf > x, tf - VS(1), tf);
    V ax = VSEL(x < VS(0), -x, x);
    return VSEL((ax < VS(8388608.0f)) & (x != VS(0)), f, x);
}
#define VSQRT(x) v_sqrt(x)
#define VMAX(a, b) VSEL((a) > (b), a, b)
#define VMIN(a, b) VSEL((a) < (b), a, b)
#define VFLOOR(x) v_floor(x)
#define VABS(x) VSEL((x) < VS(0), -(x), x)
#else
INL V v_sqrt(V x) { V r = x; UNR for (int i = 0; i < VLANES; i++) r[i] = sqrtf(x[i]); return r; }
INL V v_floor(V x) { V r = x; UNR for (int i = 0; i < VLANES; i++) r[i] = floorf(x[i]); return r; }
#define VSQRT(x) v_sqrt(x)
#define VMAX(a, b) VSEL((a) > (b), a, b)
#define VMIN(a, b) VSEL((a) < (b), a, b)
#define VFLOOR(x) v_floor(x)
#define VABS(x) VSEL((x) < VS(0), -(x), x)
#endif
#else
#ifndef REAL
#define REAL float
#endif
typedef REAL V;
typedef REAL PT;
#define VLANES 1
#define VS(x) ((REAL)(x))
#define VSEL(c, a, b) ((c) ? (a) : (b))
#define VSQRT(x) sqrt(x)
#define VMAX(a, b) fmax(a, b)
#define VMIN(a, b) fmin(a, b)
#define VFLOOR(x) floor(x)
#define VABS(x) fabs(x)
#endif
#endif

#include "go1_params.h"

#include "gmpc_idx.h"

/* ------------------------------------------------------------------ small math */
#if defined(GMPC_TRACE) && defined(GMPC_TRACE_SINCOS)
void sincos_v(V x, V *s, V *c);     /* tools/gen/trace_rvv.cc: an opaque call (g_sincos in the emitted code) */
#else
INL void sincos_v(V x, PRIV V *s, PRIV V *c)
{
    V j = VFLOOR(x * VS(0.63661977236758134) + VS(0.5));
    V y = (x - j * VS(1.5707963267341256)) - j * VS(6.0771005065061922e-11);
    V y2 = y * y;
    V sp = y + y * y2 * (VS(-1.6666666666666666e-1) + y2 * (VS(8.3333333333333332e-3) + y2 * (VS(-1.9841269841269841e-4) + y2 * VS(2.7557319223985893e-6))));
    V cp = VS(1) + y2 * (VS(-0.5) + y2 * (VS(4.1666666666666664e-2) + y2 * (VS(-1.3888888888888889e-3) + y2 * (VS(2.4801587301587302e-5) - y2 * VS(2.7557319223985888e-7)))));
    V m = j - VS(4) * VFLOOR(j * VS(0.25));
    V odd = m - VS(2) * VFLOOR(m * VS(0.5));
    V ss = VSEL(m >= VS(2), VS(-1), VS(1));
    V cs = VSEL((m > VS(0.5)) & (m < VS(2.5)), VS(-1), VS(1));
    *s = ss * VSEL(odd > VS(0.5), cp, sp);
    *c = cs * VSEL(odd > VS(0.5), sp, cp);
}
#endif
INL V atan2_v(V y, V x)
{
    V ax = VABS(x), ay = VABS(y);
    V mx = VMAX(ax, ay), mn = VMIN(ax, ay);
    V a = mn / VMAX(mx, VS(1e-30));
    V s = a * a;
    V r = a * (VS(0.99997726) + s * (VS(-0.33262347) + s * (VS(0.19354346) + s * (VS(-0.11643287) + s * (VS(0.05265332) + s * VS(-0.01172120))))));
    r = VSEL(ay > ax, VS(1.5707963267948966) - r, r);
    r = VSEL(x < VS(0), VS(3.1415926535897931) - r, r);
    return VSEL(y < VS(0), -r, r);
}
INL void cross3(const PRIV V *a, const PRIV V *b, PRIV V *o)
{
    o[0] = a[1] * b[2] - a[2] * b[1]; o[1] = a[2] * b[0] - a[0] * b[2]; o[2] = a[0] * b[1] - a[1] * b[0];
}
/* quaternion (w x y z) -> rotation matrix (body -> world), row-major */
INL void quat2mat(const PRIV V *q, PRIV V *R)
{
    V w = q[0], x = q[1], y = q[2], z = q[3];
    R[0] = VS(1) - VS(2) * (y * y + z * z); R[1] = VS(2) * (x * y - w * z); R[2] = VS(2) * (x * z + w * y);
    R[3] = VS(2) * (x * y + w * z); R[4] = VS(1) - VS(2) * (x * x + z * z); R[5] = VS(2) * (y * z - w * x);
    R[6] = VS(2) * (x * z - w * y); R[7] = VS(2) * (y * z + w * x); R[8] = VS(1) - VS(2) * (x * x + y * y);
}
/* q <- normalize(q * exp(w dt / 2)), w in the body frame (mju_quatIntegrate) */
INL void quat_integrate(PRIV V *q, const PRIV V *w, V dt)
{
    V n2 = w[0] * w[0] + w[1] * w[1] + w[2] * w[2];
    V nw = VSQRT(n2);
    V sh, ch;
    sincos_v(VS(0.5) * dt * nw, &sh, &ch);
    V f = VSEL(nw > VS(1e-12), sh / VMAX(nw, VS(1e-12)), VS(0.5) * dt);
    V d1 = f * w[0], d2 = f * w[1], d3 = f * w[2];
    V a0 = q[0] * ch - q[1] * d1 - q[2] * d2 - q[3] * d3;
    V a1 = q[0] * d1 + q[1] * ch + q[2] * d3 - q[3] * d2;
    V a2 = q[0] * d2 - q[1] * d3 + q[2] * ch + q[3] * d1;
    V a3 = q[0] * d3 + q[1] * d2 - q[2] * d1 + q[3] * ch;
    V inv = VS(1) / VSQRT(a0 * a0 + a1 * a1 + a2 * a2 + a3 * a3);
    q[0] = a0 * inv; q[1] = a1 * inv; q[2] = a2 * inv; q[3] = a3 * inv;
}

/* ------------------------------------------------------------------ spatial algebra (angular, linear), body coordinates
 * Articulated inertia: [[A, B], [B^T, C]], A and C symmetric packed (00 11 22 01 02 12), B row-major 3x3: 21 values
 * (A 0-5, B 6-14, C 15-20). */
#define SA(i) (i)
#define SB(i, j) (6 + 3 * (i) + (j))
#define SC(i) (15 + (i))
INL V symget(const PRIV V *s, int i, int j)
{
    if (i == j) return s[i];
    int k = i + j; /* (0,1) -> 3, (0,2) -> 4, (1,2) -> 5 */
    return s[k == 1 ? 3 : (k == 2 ? 4 : 5)];
}
/* R_axis(q) S R_axis(q)^T for symmetric S (axis 0 = x, 1 = y) */
INL void rot_sym(int axis, V c, V s, PRIV V *S)
{
    V a00 = S[0], a11 = S[1], a22 = S[2], a01 = S[3], a02 = S[4], a12 = S[5];
    V cc = c * c, ss = s * s, cs = c * s;
    if (axis == 0) {
        S[1] = cc * a11 - VS(2) * cs * a12 + ss * a22; S[2] = ss * a11 + VS(2) * cs * a12 + cc * a22;
        S[3] = c * a01 - s * a02; S[4] = s * a01 + c * a02; S[5] = cs * (a11 - a22) + (cc - ss) * a12;
    } else {
        S[0] = cc * a00 + VS(2) * cs * a02 + ss * a22; S[2] = ss * a00 - VS(2) * cs * a02 + cc * a22;
        S[3] = c * a01 + s * a12; S[4] = cs * (a22 - a00) + (cc - ss) * a02; S[5] = -s * a01 + c * a12;
    }
}
/* R B R^T for a full 3x3 B */
INL void rot_full(int axis, V c, V s, PRIV V *B)
{
    V t[9];
    if (axis == 0) {
        UNR for (int j = 0; j < 3; j++) { t[j] = B[j]; t[3 + j] = c * B[3 + j] - s * B[6 + j]; t[6 + j] = s * B[3 + j] + c * B[6 + j]; }
        UNR for (int i = 0; i < 3; i++) { B[3 * i] = t[3 * i]; B[3 * i + 1] = c * t[3 * i + 1] - s * t[3 * i + 2]; B[3 * i + 2] = s * t[3 * i + 1] + c * t[3 * i + 2]; }
    } else {
        UNR for (int j = 0; j < 3; j++) { t[j] = c * B[j] + s * B[6 + j]; t[3 + j] = B[3 + j]; t[6 + j] = -s * B[j] + c * B[6 + j]; }
        UNR for (int i = 0; i < 3; i++) { B[3 * i] = c * t[3 * i] + s * t[3 * i + 2]; B[3 * i + 1] = t[3 * i + 1]; B[3 * i + 2] = -s * t[3 * i] + c * t[3 * i + 2]; }
    }
}
/* E x (parent -> child coordinates; E = R_axis(q)^T) and E^T x */
INL void rotT_vec(int axis, V c, V s, const PRIV V *x, PRIV V *o)
{
    if (axis == 0) { o[0] = x[0]; o[1] = c * x[1] + s * x[2]; o[2] = -s * x[1] + c * x[2]; }
    else { o[0] = c * x[0] - s * x[2]; o[1] = x[1]; o[2] = s * x[0] + c * x[2]; }
}
INL void rot_vec(int axis, V c, V s, const PRIV V *x, PRIV V *o)
{
    if (axis == 0) { o[0] = x[0]; o[1] = c * x[1] - s * x[2]; o[2] = s * x[1] + c * x[2]; }
    else { o[0] = c * x[0] + s * x[2]; o[1] = x[1]; o[2] = -s * x[0] + c * x[2]; }
}
/* X^T IA X: child articulated inertia (child coords) -> parent origin / coords; child origin at r, rotation (axis, c, s) */
INL void ia_to_parent(int axis, V c, V s, V rx, V ry, V rz, PRIV V *I)
{
    rot_sym(axis, c, s, I);
    rot_full(axis, c, s, I + 6);
    rot_sym(axis, c, s, I + 15);
    /* shift: A' = A - P - P^T - [r]x Q, B' = B - Q^T, with P = B [r]x, Q = C [r]x */
    V P[9], Q[9], C[9];
    UNR for (int i = 0; i < 3; i++) UNR for (int j = 0; j < 3; j++) C[3 * i + j] = symget(I + 15, i, j);
    UNR for (int i = 0; i < 3; i++) {
        V b0 = I[SB(i, 0)], b1 = I[SB(i, 1)], b2 = I[SB(i, 2)];      /* row x [r]x = row cross r */
        P[3 * i] = b1 * rz - b2 * ry; P[3 * i + 1] = b2 * rx - b0 * rz; P[3 * i + 2] = b0 * ry - b1 * rx;
        V c0 = C[3 * i], c1 = C[3 * i + 1], c2 = C[3 * i + 2];
        Q[3 * i] = c1 * rz - c2 * ry; Q[3 * i + 1] = c2 * rx - c0 * rz; Q[3 * i + 2] = c0 * ry - c1 * rx;
    }
    /* RQ = [r]x Q: column j = r x Q[:, j] */
    V RQ00 = ry * Q[6] - rz * Q[3], RQ11 = rz * Q[1] - rx * Q[7], RQ22 = rx * Q[5] - ry * Q[2];
    V RQ01 = ry * Q[7] - rz * Q[4], RQ02 = ry * Q[8] - rz * Q[5], RQ12 = rz * Q[2] - rx * Q[8];
    I[0] = I[0] - VS(2) * P[0] - RQ00; I[1] = I[1] - VS(2) * P[4] - RQ11; I[2] = I[2] - VS(2) * P[8] - RQ22;
    I[3] = I[3] - P[1] - P[3] - RQ01; I[4] = I[4] - P[2] - P[6] - RQ02; I[5] = I[5] - P[5] - P[7] - RQ12;
    UNR for (int i = 0; i < 3; i++) UNR for (int j = 0; j < 3; j++) I[SB(i, j)] = I[SB(i, j)] - Q[3 * j + i];
}
/* rigid-body inertia (m, h, I_O) -> articulated form */
INL void ia_rigid(const PRIV V *b, PRIV V *I)   /* b: mass, h[3], IO[6] */
{
    UNR for (int i = 0; i < 6; i++) I[i] = (b[4 + i]);
    I[SB(0, 0)] = VS(0); I[SB(0, 1)] = (-b[3]); I[SB(0, 2)] = (b[2]);
    I[SB(1, 0)] = (b[3]); I[SB(1, 1)] = VS(0); I[SB(1, 2)] = (-b[1]);
    I[SB(2, 0)] = (-b[2]); I[SB(2, 1)] = (b[1]); I[SB(2, 2)] = VS(0);
    I[15] = (b[0]); I[16] = (b[0]); I[17] = (b[0]); I[18] = VS(0); I[19] = VS(0); I[20] = VS(0);
}
/* bias force of a rigid body: v x* (I v), v = (w, u) */
INL void rigid_bias(const PRIV V *b, const PRIV V *v, PRIV V *p)
{
    V m = (b[0]);
    V h[3] = {(b[1]), (b[2]), (b[3])};
    const PRIV V *w = v, *u = v + 3;
    V n[3], f[3], t[3];
    n[0] = (b[4]) * w[0] + (b[7]) * w[1] + (b[8]) * w[2];
    n[1] = (b[7]) * w[0] + (b[5]) * w[1] + (b[9]) * w[2];
    n[2] = (b[8]) * w[0] + (b[9]) * w[1] + (b[6]) * w[2];
    cross3(h, u, t); n[0] += t[0]; n[1] += t[1]; n[2] += t[2];
    cross3(h, w, t); f[0] = m * u[0] - t[0]; f[1] = m * u[1] - t[1]; f[2] = m * u[2] - t[2];
    V a[3], c2[3];
    cross3(w, n, a); cross3(u, f, c2);
    p[0] = a[0] + c2[0]; p[1] = a[1] + c2[1]; p[2] = a[2] + c2[2];
    cross3(w, f, a);
    p[3] = a[0]; p[4] = a[1]; p[5] = a[2];
}

/* ------------------------------------------------------------------ heightmap patch, bilinear as dial_go1._hlookup (clamped to
 * the patch). Map A: height, d/dx, d/dy (np.gradient of the patch), foothold cost; map B: filled (0.2 m max filter), 0, 0, 0.
 * GPU: two RGBA float images; CPU: one n x n x 8 array (A = maps, B = maps + 4). */
typedef struct { V x, y, z, w; } H4;
#if defined(GMPC_TRACE)
#define UNROLL
H4 hmap(MAPT m, CP float *P, V x, V y);    /* tools/gen/trace.cc: an opaque call in the emitted code */
#elif defined(__OPENCL_VERSION__)
#define UNROLL _Pragma("unroll")
#if HMAP_HW
__constant sampler_t GM_LIN = CLK_NORMALIZED_COORDS_FALSE | CLK_ADDRESS_CLAMP_TO_EDGE | CLK_FILTER_LINEAR;
INL H4 hmap(MAPT m, CP float *P, V x, V y)       /* the sampler's bilinear filter: one read, reduced weight precision */
{
    float n1 = PRM(GP_MAPN) - 1.0f, ir = 1.0f / PRM(GP_MAPRES);
    float fx = clamp((x - PRM(GP_CX)) * ir + 0.5f * n1, 0.0f, n1 - 1.001f);
    float fy = clamp((y - PRM(GP_CY)) * ir + 0.5f * n1, 0.0f, n1 - 1.001f);
    float4 r = read_imagef(m, GM_LIN, (float2)(fx + 0.5f, fy + 0.5f));
    H4 o = {r.x, r.y, r.z, r.w};
    return o;
}
#else
INL H4 hmap(MAPT m, CP float *P, V x, V y)
{
    float n1 = PRM(GP_MAPN) - 1.0f, ir = 1.0f / PRM(GP_MAPRES);
    float fx = clamp((x - PRM(GP_CX)) * ir + 0.5f * n1, 0.0f, n1 - 1.001f);
    float fy = clamp((y - PRM(GP_CY)) * ir + 0.5f * n1, 0.0f, n1 - 1.001f);
    float flx = floor(fx), fly = floor(fy);
    int ix = (int)flx, iy = (int)fly;
    float tx = fx - flx, ty = fy - fly;
    float4 h00 = read_imagef(m, GM_SMP, (int2)(ix, iy)), h01 = read_imagef(m, GM_SMP, (int2)(ix + 1, iy));
    float4 h10 = read_imagef(m, GM_SMP, (int2)(ix, iy + 1)), h11 = read_imagef(m, GM_SMP, (int2)(ix + 1, iy + 1));
    float4 r = (h00 * (1.0f - tx) + h01 * tx) * (1.0f - ty) + (h10 * (1.0f - tx) + h11 * tx) * ty;
    H4 o = {r.x, r.y, r.z, r.w};
    return o;
}
#endif
#else
#define UNROLL
#ifdef GMPC_VEC
typedef float HR;
#else
typedef V HR;
#endif
INL void hmap1(MAPT m, CP float *P, HR x, HR y, HR *o)
{
    int n = (int)PRM(GP_MAPN);
    HR n1 = (HR)(n - 1), ir = (HR)1 / (HR)PRM(GP_MAPRES);
    HR fx = (x - (HR)PRM(GP_CX)) * ir + (HR)0.5 * n1, fy = (y - (HR)PRM(GP_CY)) * ir + (HR)0.5 * n1;
    HR lim = n1 - (HR)1.001;
    if (!(fx == fx)) fx = 0;      /* NaN-safe index (a diverged sample must not read outside the patch) */
    if (!(fy == fy)) fy = 0;
    fx = fx < 0 ? 0 : (fx > lim ? lim : fx); fy = fy < 0 ? 0 : (fy > lim ? lim : fy);
#if defined(GMPC_VEC) && defined(__riscv) && !defined(GMPC_RV_LIBM)
    /* k1-envelope: fx, fy are clamped to [0, lim] here, so floor = truncation (+-0 kept as is): no libm call */
    HR flx = fx == 0 ? fx : (HR)(int)fx, fly = fy == 0 ? fy : (HR)(int)fy;
#else
    HR flx = floor(fx), fly = floor(fy);
#endif
    int ix = (int)flx, iy = (int)fly;
    HR tx = fx - flx, ty = fy - fly;
    const float *a = m + 8 * (iy * n + ix), *b = a + 8 * n;
    for (int c = 0; c < 4; c++) o[c] = (a[c] * (1 - tx) + a[8 + c] * tx) * (1 - ty) + (b[c] * (1 - tx) + b[8 + c] * tx) * ty;
}
#if defined(GMPC_RVVF) && defined(__riscv_vector) && !defined(GMPC_RVVF_SCALAR_HMAP)
/* k1-opt2: hmap1's arithmetic on eight lanes at once, the corner values by indexed loads (vluxei32); same expressions
 * and clamps as hmap1 (floor = truncation after the clamp), so the same bits per lane */
#ifndef HMAP_ATTR
#define HMAP_ATTR static inline __attribute__((always_inline))
#endif
HMAP_ATTR H4 hmap(MAPT m, CP float *P, V x, V y)
{
    int n = (int)PRM(GP_MAPN);
    float n1 = (float)(n - 1), ir = (float)1 / (float)PRM(GP_MAPRES);
    /* fma(ir, x - cx, n1 / 2) as hmap1; x - cx by intrinsic so an inlined caller's x = a * b cannot fuse into it */
    V fx = __riscv_vfmacc_vf_f32m1(VS((float)0.5 * n1), ir, __riscv_vfsub_vf_f32m1(x, PRM(GP_CX), 8), 8);
    V fy = __riscv_vfmacc_vf_f32m1(VS((float)0.5 * n1), ir, __riscv_vfsub_vf_f32m1(y, PRM(GP_CY), 8), 8);
    float lim = n1 - (float)1.001;
    /* hmap1's NaN -> 0 and clamp to [0, lim] as min(max(fx, +0), lim): RVV fmax returns the non-NaN operand (NaN -> 0) and
     * orders -0 below +0, so fx is never -0 here; hmap1 keeps a -0 but its floor is then -0 too and tx = +0 either way,
     * ix = 0: the same tx, ix in every case. Then floor = truncation (fx >= 0), no masks. */
    fx = __riscv_vfmin_vf_f32m1(__riscv_vfmax_vf_f32m1(fx, 0.0f, 8), lim, 8);
    fy = __riscv_vfmin_vf_f32m1(__riscv_vfmax_vf_f32m1(fy, 0.0f, 8), lim, 8);
    vint32m1_t ix = __riscv_vfcvt_rtz_x_f_v_i32m1(fx, 8), iy = __riscv_vfcvt_rtz_x_f_v_i32m1(fy, 8);
    V flx = __riscv_vfcvt_f_x_v_f32m1(ix, 8), fly = __riscv_vfcvt_f_x_v_f32m1(iy, 8);
    V tx = fx - flx, ty = fy - fly, omtx = 1 - tx, omty = 1 - ty;
    vuint32m1_t oa = __riscv_vreinterpret_v_i32m1_u32m1(__riscv_vsll_vx_i32m1(__riscv_vmacc_vx_i32m1(ix, n, iy, 8), 5, 8));
    vuint32m1_t ob = __riscv_vadd_vx_u32m1(oa, 32 * n, 8);
    V o[4];
    UNR for (int c = 0; c < 4; c++) {
        V a0 = __riscv_vluxei32_v_f32m1(m + c, oa, 8), a1 = __riscv_vluxei32_v_f32m1(m + 8 + c, oa, 8);
        V b0 = __riscv_vluxei32_v_f32m1(m + c, ob, 8), b1 = __riscv_vluxei32_v_f32m1(m + 8 + c, ob, 8);
        /* hmap1's contraction (GCC -ffp-contract=fast fuses the left product): fma(a0, 1 - tx, a1 tx), then
         * fma(A, 1 - ty, B ty); written out so the vector build cannot pick the other product */
        V A = __riscv_vfmacc_vv_f32m1(a1 * tx, a0, omtx, 8), Bv = __riscv_vfmacc_vv_f32m1(b1 * tx, b0, omtx, 8);
        o[c] = __riscv_vfmacc_vv_f32m1(Bv * ty, A, omty, 8);
    }
    H4 r = {o[0], o[1], o[2], o[3]};
    return r;
}
#else
INL H4 hmap(MAPT m, CP float *P, V x, V y)
{
    H4 r;
#ifdef GMPC_VEC
    for (int i = 0; i < VLANES; i++) {
        float o[4];
        hmap1(m, P, x[i], y[i], o);
        r.x[i] = o[0]; r.y[i] = o[1]; r.z[i] = o[2]; r.w[i] = o[3];
    }
#else
    V o[4];
    hmap1(m, P, x, y, o);
    r.x = o[0]; r.y = o[1]; r.z = o[2]; r.w = o[3];
#endif
    return r;
}
#endif
#endif

/* ------------------------------------------------------------------ full-order model, per leg */
typedef struct {
    V c[3], s[3];          /* joint cos / sin */
    V U[3][6], Dinv[3], u[3], cb[3][6];
    V foot[3];             /* foot centre, world (before the step) */
    V fn;                  /* normal contact force (N) */
} LegW;

/* body k (0 hip, 1 thigh, 2 calf) of leg L (FR FL RR RL): b = r[3], mass, h[3], IO[6] (xx yy zz xy xz yz), from the FR
 * leg by mirror signs: x on the hip of the rear legs, y on hip and thigh of the left legs (asserted by export_go1.py) */
INL void legp(int L, int k, PRIV V *b)
{
    CP PT *g = G_LEG0 + k * G_LEGROW;
#if defined(GMPC_TRACE)
    /* L = -1: the lane's own leg, signs SX / SY set by the kernel */
    V sx = L < 0 ? (k == 0 ? tin("SX") : VS(1)) : ((k == 0 && L >= 2) ? VS(-1) : VS(1));
    V sy = L < 0 ? (k < 2 ? tin("SY") : VS(1)) : ((k < 2 && (L & 1)) ? VS(-1) : VS(1));
#else
    V sx = (k == 0 && L >= 2) ? VS(-1) : VS(1);
    V sy = (k < 2 && (L & 1)) ? VS(-1) : VS(1);
#endif
    b[0] = sx * g[0]; b[1] = sy * g[1]; b[2] = VS(g[2]);
    b[3] = VS(g[4]); b[4] = sx * g[5]; b[5] = sy * g[6]; b[6] = VS(g[7]);
    b[7] = VS(g[8]); b[8] = VS(g[9]); b[9] = VS(g[10]); b[10] = sx * sy * g[11]; b[11] = sx * g[12]; b[12] = sy * g[13];
}
INL void trunkp(PRIV V *b) { UNR for (int i = 0; i < 10; i++) b[i] = VS(G_TRUNK[i]); }

/* phase 1: outward velocities, contact, inward articulated inertia; contributes IAo (21) and pAo (6) at the trunk.
 * Rb: trunk rotation (body -> world), pb: trunk origin (world), v0: trunk spatial velocity (w_b, v_b) in trunk coords,
 * dts: physics step (implicit actuator damping and the linearly implicit contact). Joint axes: hip x, thigh y, calf y. */
INL void fo_leg_phase1(int L, CP float *P, MAPT hm, const PRIV V *Rb, const PRIV V *pb, const PRIV V *v0,
                       const PRIV V *q, const PRIV V *qd, const PRIV V *tgt, V dts, PRIV LegW *W, PRIV V *IAo, PRIV V *pAo)
{
    V vk[3][6], b[13];
    UNROLL for (int k = 0; k < 3; k++) sincos_v(q[k], &W->s[k], &W->c[k]);
    /* outward */
    UNROLL for (int k = 0; k < 3; k++) {
        const PRIV V *vp = k == 0 ? v0 : vk[k - 1];
        int ax = k == 0 ? 0 : 1;
        legp(L, k, b);
        V t[3], wr[3];
        cross3(vp, b, wr);
        t[0] = vp[3] + wr[0]; t[1] = vp[4] + wr[1]; t[2] = vp[5] + wr[2];
        rotT_vec(ax, W->c[k], W->s[k], vp, vk[k]);
        rotT_vec(ax, W->c[k], W->s[k], t, vk[k] + 3);
        vk[k][ax] += qd[k];
        /* c = v x (S qd): (w x e qd, u x e qd) */
        V e[3] = {VS(0), VS(0), VS(0)}; e[ax] = qd[k];
        cross3(vk[k], e, W->cb[k]); cross3(vk[k] + 3, e, W->cb[k] + 3);
    }
    /* world pose of the calf and the foot */
    V R3[9];
    {
        V R1[9], R2[9], ph[3];
        V c = W->c[0], s = W->s[0];
        legp(L, 0, b);
        UNR for (int i = 0; i < 3; i++) {
            R1[3 * i] = Rb[3 * i]; R1[3 * i + 1] = c * Rb[3 * i + 1] + s * Rb[3 * i + 2]; R1[3 * i + 2] = -s * Rb[3 * i + 1] + c * Rb[3 * i + 2];
            ph[i] = pb[i] + Rb[3 * i] * b[0] + Rb[3 * i + 1] * b[1] + Rb[3 * i + 2] * b[2];
        }
        c = W->c[1]; s = W->s[1];
        legp(L, 1, b);
        UNR for (int i = 0; i < 3; i++) {
            R2[3 * i] = c * R1[3 * i] - s * R1[3 * i + 2]; R2[3 * i + 1] = R1[3 * i + 1]; R2[3 * i + 2] = s * R1[3 * i] + c * R1[3 * i + 2];
            ph[i] += R1[3 * i] * b[0] + R1[3 * i + 1] * b[1] + R1[3 * i + 2] * b[2];
        }
        c = W->c[2]; s = W->s[2];
        legp(L, 2, b);
        UNR for (int i = 0; i < 3; i++) {
            R3[3 * i] = c * R2[3 * i] - s * R2[3 * i + 2]; R3[3 * i + 1] = R2[3 * i + 1]; R3[3 * i + 2] = s * R2[3 * i] + c * R2[3 * i + 2];
            ph[i] += R2[3 * i] * b[0] + R2[3 * i + 1] * b[1] + R2[3 * i + 2] * b[2];
        }
        UNR for (int i = 0; i < 3; i++) W->foot[i] = ph[i] + R3[3 * i + 2] * VS(G_FOOT_Z);
    }
    /* contact: sphere (G_FOOT_R) against the bilinear patch */
    V fext[6];
    {
        /* the foot's tangent plane (dial_go1._place_planes): through (x, y, h(x, y)), normal from the bilinear slope maps */
        H4 hh = hmap(hm, P, W->foot[0], W->foot[1]);
        V gx = hh.y, gy = hh.z;
        {   /* GP_SLOPEMAX > 0: clamp |grad h| (loco-hybrid lip fix option) */
            V smax = VS(PRM(GP_SLOPEMAX));
            V gn = VSQRT(gx * gx + gy * gy);
            V sc = VSEL(smax > VS(0), VMIN(VS(1), smax / VMAX(gn, VS(1e-6))), VS(1));
            gx = gx * sc; gy = gy * sc;
        }
        V ninv = VS(1) / VSQRT(VS(1) + gx * gx + gy * gy);
        V nw[3] = {-gx * ninv, -gy * ninv, ninv};
        V pen = VS(G_FOOT_R) - (W->foot[2] - hh.x) * ninv;
        {   /* GP_PENMAX > 0: cap the penetration so a height step under a foot cannot inject k x step (lip fix) */
            V pmax = VS(PRM(GP_PENMAX));
            pen = VSEL(pmax > VS(0), VMIN(pen, pmax), pen);
        }
        /* foot centre velocity: calf coords -> world */
        V pf[3] = {VS(0), VS(0), VS(G_FOOT_Z)}, vc[3], vw[3];
        cross3(vk[2], pf, vc); vc[0] += vk[2][3]; vc[1] += vk[2][4]; vc[2] += vk[2][5];
        UNR for (int i = 0; i < 3; i++) vw[i] = R3[3 * i] * vc[0] + R3[3 * i + 1] * vc[1] + R3[3 * i + 2] * vc[2];
        V vn = vw[0] * nw[0] + vw[1] * nw[1] + vw[2] * nw[2];
        V vt[3] = {vw[0] - vn * nw[0], vw[1] - vn * nw[1], vw[2] - vn * nw[2]};
        V kn = VS(PRM(GP_KN)), bn = VS(PRM(GP_BN)), mu = VS(PRM(GP_MU));
        V act = VSEL(pen > VS(0), VS(1), VS(0));
        /* linearly implicit spring-damper when GP_MEFF > 0: F = (k pen - (b + dt k) vn) / (1 + dt (b + dt k) / me) */
        V meff = VS(PRM(GP_MEFF));
        V imp = VSEL(meff > VS(0), VS(1), VS(0)), ime = VSEL(meff > VS(0), VS(1) / VMAX(meff, VS(1e-9)), VS(0));
        V bi = bn + imp * dts * kn;
        V fn = act * VMAX((kn * pen - bi * vn) / (VS(1) + dts * bi * ime), VS(0));
        V vtn = VSQRT(vt[0] * vt[0] + vt[1] * vt[1] + vt[2] * vt[2] + VS(PRM(GP_VEPS)) * VS(PRM(GP_VEPS)));
        V slope = mu * fn / vtn;
        V sl = slope / (VS(1) + dts * slope * ime);
        V Fw[3] = {fn * nw[0] - sl * vt[0], fn * nw[1] - sl * vt[1], fn * nw[2] - sl * vt[2]};
        W->fn = fn;
        V Fc[3], nc[3], pc[3];
        UNR for (int i = 0; i < 3; i++) { Fc[i] = R3[i] * Fw[0] + R3[3 + i] * Fw[1] + R3[6 + i] * Fw[2]; nc[i] = R3[i] * nw[0] + R3[3 + i] * nw[1] + R3[6 + i] * nw[2]; }
        UNR for (int i = 0; i < 3; i++) pc[i] = pf[i] - VS(G_FOOT_R) * nc[i];
        cross3(pc, Fc, fext); fext[3] = Fc[0]; fext[4] = Fc[1]; fext[5] = Fc[2];
    }
    /* inward */
    V IA[21], pA[6];
    legp(L, 2, b);
    ia_rigid(b + 3, IA);
    rigid_bias(b + 3, vk[2], pA);
    UNR for (int i = 0; i < 6; i++) pA[i] -= fext[i];
    UNROLL for (int k = 2; k >= 0; k--) {
        int ax = k == 0 ? 0 : 1;
        CP PT *a = G_ACT + 4 * k;
        V tau = VS(a[0]) * (tgt[k] - q[k]) - VS(a[1]) * qd[k];
        tau = VMAX(VMIN(tau, VS(a[2])), VS(-a[2]));
        PRIV V *U = W->U[k];
        UNR for (int i = 0; i < 3; i++) { U[i] = symget(IA, i, ax); U[3 + i] = IA[SB(ax, i)]; }
        V D = U[ax] + VS(a[3]) + dts * VS(a[1]) * VS(PRM(GP_IMPKD));
        /* joint limit (GP_JLIM): one-sided spring-damper beyond the MJCF range, MuJoCo's limit reference acceleration
         * a = -(k r + b qd), k = 1 / (dmax tc)^2, b = 2 / (dmax tc), tc = max(solref, 2 dt), scaled by the articulated joint
         * inertia (U[ax] + armature) to a torque; it only pushes back into the range */
        {
            V jl = VS(G_JRANGE[2 * k]), jh = VS(G_JRANGE[2 * k + 1]);
            V r = VMAX(q[k] - jh, VS(0)) + VMIN(q[k] - jl, VS(0));
            V tc = VMAX(VS(G_JLIM_TC), VS(2) * dts) * VS(G_JLIM_DMAX);
            V al = -(r / (tc * tc) + VS(2) * qd[k] / tc);
            V tl = (U[ax] + VS(a[3])) * al;
            tl = VSEL(r > VS(0), VMIN(tl, VS(0)), VSEL(r < VS(0), VMAX(tl, VS(0)), VS(0)));
            tau += VS(PRM(GP_JLIM)) * tl;
        }
        V Di = VS(1) / D;
        V u = tau - pA[ax];
        W->Dinv[k] = Di; W->u[k] = u;
        /* Ia = IA - U U^T / D */
        IA[0] -= U[0] * U[0] * Di; IA[1] -= U[1] * U[1] * Di; IA[2] -= U[2] * U[2] * Di;
        IA[3] -= U[0] * U[1] * Di; IA[4] -= U[0] * U[2] * Di; IA[5] -= U[1] * U[2] * Di;
        UNR for (int i = 0; i < 3; i++) UNR for (int j = 0; j < 3; j++) IA[SB(i, j)] -= U[i] * U[3 + j] * Di;
        IA[15] -= U[3] * U[3] * Di; IA[16] -= U[4] * U[4] * Di; IA[17] -= U[5] * U[5] * Di;
        IA[18] -= U[3] * U[4] * Di; IA[19] -= U[3] * U[5] * Di; IA[20] -= U[4] * U[5] * Di;
        /* pa = pA + Ia c + U u / D */
        PRIV V *cb = W->cb[k];
        V uD = u * Di;
        V pa[6];
        UNR for (int i = 0; i < 3; i++) {
            pa[i] = pA[i] + symget(IA, i, 0) * cb[0] + symget(IA, i, 1) * cb[1] + symget(IA, i, 2) * cb[2]
                  + IA[SB(i, 0)] * cb[3] + IA[SB(i, 1)] * cb[4] + IA[SB(i, 2)] * cb[5] + U[i] * uD;
            pa[3 + i] = pA[3 + i] + IA[SB(0, i)] * cb[0] + IA[SB(1, i)] * cb[1] + IA[SB(2, i)] * cb[2]
                      + symget(IA + 15, i, 0) * cb[3] + symget(IA + 15, i, 1) * cb[4] + symget(IA + 15, i, 2) * cb[5] + U[3 + i] * uD;
        }
        /* to the parent: IA_p += X^T Ia X, pA_p += X^T pa = (E^T n + r x E^T f, E^T f) */
        legp(L, k, b);
        ia_to_parent(ax, W->c[k], W->s[k], b[0], b[1], b[2], IA);
        V nn[3], ff[3], rf[3];
        rot_vec(ax, W->c[k], W->s[k], pa, nn); rot_vec(ax, W->c[k], W->s[k], pa + 3, ff);
        cross3(b, ff, rf);
        V pp[6] = {nn[0] + rf[0], nn[1] + rf[1], nn[2] + rf[2], ff[0], ff[1], ff[2]};
        if (k > 0) {
            V Ir[21], bp[6];
            legp(L, k - 1, b);
            ia_rigid(b + 3, Ir);
            rigid_bias(b + 3, vk[k - 1], bp);
            UNR for (int i = 0; i < 21; i++) IA[i] += Ir[i];
            UNR for (int i = 0; i < 6; i++) pA[i] = bp[i] + pp[i];
        } else {
            UNR for (int i = 0; i < 21; i++) IAo[i] = IA[i];
            UNR for (int i = 0; i < 6; i++) pAo[i] = pp[i];
        }
    }
}

/* trunk: IA0 a = -pA0 (6x6 SPD, packed Cholesky); IA0 / pA0 already include the trunk's own inertia and bias */
INL void fo_trunk_solve(const PRIV V *I, const PRIV V *p, PRIV V *a)
{
    V M[21];   /* lower triangle, row-major: M[i*(i+1)/2 + j] */
    UNR for (int i = 0; i < 6; i++) UNR for (int j = 0; j <= i; j++) {
        V x;
        if (i < 3) x = symget(I, i, j);
        else if (j < 3) x = I[SB(j, i - 3)];
        else x = symget(I + 15, i - 3, j - 3);
        M[i * (i + 1) / 2 + j] = x;
    }
    V dinv[6];
    UNR for (int j = 0; j < 6; j++) {
        V d = M[j * (j + 1) / 2 + j];
        UNR for (int k = 0; k < j; k++) d -= M[j * (j + 1) / 2 + k] * M[j * (j + 1) / 2 + k];
        d = VSQRT(d);
        V di = VS(1) / d;
        dinv[j] = di;
        UNR for (int i = j + 1; i < 6; i++) {
            V x = M[i * (i + 1) / 2 + j];
            UNR for (int k = 0; k < j; k++) x -= M[i * (i + 1) / 2 + k] * M[j * (j + 1) / 2 + k];
            M[i * (i + 1) / 2 + j] = x * di;
        }
    }
    V y[6];
    UNR for (int i = 0; i < 6; i++) { V x = -p[i]; UNR for (int k = 0; k < i; k++) x -= M[i * (i + 1) / 2 + k] * y[k]; y[i] = x * dinv[i]; }
    UNR for (int i = 5; i >= 0; i--) { V x = y[i]; UNR for (int k = i + 1; k < 6; k++) x -= M[k * (k + 1) / 2 + i] * a[k]; a[i] = x * dinv[i]; }
}
/* straight-line version (scripts/gen_solve.py): named scalars instead of an array */
INL void fo_trunk_solve_s(const PRIV V *I, const PRIV V *p, PRIV V *a)
{
    V m00 = I[0];
    V m10 = I[3];
    V m11 = I[1];
    V m20 = I[4];
    V m21 = I[5];
    V m22 = I[2];
    V m30 = I[6];
    V m31 = I[9];
    V m32 = I[12];
    V m33 = I[15];
    V m40 = I[7];
    V m41 = I[10];
    V m42 = I[13];
    V m43 = I[18];
    V m44 = I[16];
    V m50 = I[8];
    V m51 = I[11];
    V m52 = I[14];
    V m53 = I[19];
    V m54 = I[20];
    V m55 = I[17];
    V d0 = VS(1) / VSQRT(m00);
    m10 = (m10) * d0;
    m20 = (m20) * d0;
    m30 = (m30) * d0;
    m40 = (m40) * d0;
    m50 = (m50) * d0;
    V d1 = VS(1) / VSQRT(m11 - m10 * m10);
    m21 = (m21 - m20 * m10) * d1;
    m31 = (m31 - m30 * m10) * d1;
    m41 = (m41 - m40 * m10) * d1;
    m51 = (m51 - m50 * m10) * d1;
    V d2 = VS(1) / VSQRT(m22 - m20 * m20 - m21 * m21);
    m32 = (m32 - m30 * m20 - m31 * m21) * d2;
    m42 = (m42 - m40 * m20 - m41 * m21) * d2;
    m52 = (m52 - m50 * m20 - m51 * m21) * d2;
    V d3 = VS(1) / VSQRT(m33 - m30 * m30 - m31 * m31 - m32 * m32);
    m43 = (m43 - m40 * m30 - m41 * m31 - m42 * m32) * d3;
    m53 = (m53 - m50 * m30 - m51 * m31 - m52 * m32) * d3;
    V d4 = VS(1) / VSQRT(m44 - m40 * m40 - m41 * m41 - m42 * m42 - m43 * m43);
    m54 = (m54 - m50 * m40 - m51 * m41 - m52 * m42 - m53 * m43) * d4;
    V d5 = VS(1) / VSQRT(m55 - m50 * m50 - m51 * m51 - m52 * m52 - m53 * m53 - m54 * m54);
    V y0 = (-p[0]) * d0;
    V y1 = (-p[1] - m10 * y0) * d1;
    V y2 = (-p[2] - m20 * y0 - m21 * y1) * d2;
    V y3 = (-p[3] - m30 * y0 - m31 * y1 - m32 * y2) * d3;
    V y4 = (-p[4] - m40 * y0 - m41 * y1 - m42 * y2 - m43 * y3) * d4;
    V y5 = (-p[5] - m50 * y0 - m51 * y1 - m52 * y2 - m53 * y3 - m54 * y4) * d5;
    V a5 = (y5) * d5;
    V a4 = (y4 - m54 * a5) * d4;
    V a3 = (y3 - m43 * a4 - m53 * a5) * d3;
    V a2 = (y2 - m32 * a3 - m42 * a4 - m52 * a5) * d2;
    V a1 = (y1 - m21 * a2 - m31 * a3 - m41 * a4 - m51 * a5) * d1;
    V a0 = (y0 - m10 * a1 - m20 * a2 - m30 * a3 - m40 * a4 - m50 * a5) * d0;
    a[0] = a0; a[1] = a1; a[2] = a2; a[3] = a3; a[4] = a4; a[5] = a5;
}

#ifdef SOLVE_S
#define fo_trunk_solve fo_trunk_solve_s
#endif
INL void fo_trunk_init(const PRIV V *v0, PRIV V *IA, PRIV V *pA)
{
    V b[10];
    trunkp(b);
    ia_rigid(b, IA);
    rigid_bias(b, v0, pA);
}
/* phase 2: joint accelerations from the trunk's (gravity-free) spatial acceleration a0 */
INL void fo_leg_phase2(int L, const PRIV LegW *W, const PRIV V *a0, PRIV V *qdd)
{
    V ak[6], ap[6], b[13];
    UNR for (int i = 0; i < 6; i++) ap[i] = a0[i];
    UNROLL for (int k = 0; k < 3; k++) {
        int ax = k == 0 ? 0 : 1;
        legp(L, k, b);
        V wr[3], t[3];
        cross3(ap, b, wr);
        t[0] = ap[3] + wr[0]; t[1] = ap[4] + wr[1]; t[2] = ap[5] + wr[2];
        rotT_vec(ax, W->c[k], W->s[k], ap, ak);
        rotT_vec(ax, W->c[k], W->s[k], t, ak + 3);
        UNR for (int i = 0; i < 6; i++) ak[i] += W->cb[k][i];
        const PRIV V *U = W->U[k];
        V x = W->u[k] - (U[0] * ak[0] + U[1] * ak[1] + U[2] * ak[2] + U[3] * ak[3] + U[4] * ak[4] + U[5] * ak[5]);
        qdd[k] = x * W->Dinv[k];
        ak[ax] += qdd[k];
        UNR for (int i = 0; i < 6; i++) ap[i] = ak[i];
    }
}
/* base (MuJoCo free joint: p, quat, v world, w body); semi-implicit Euler */
typedef struct { V p[3], q[4], v[3], w[3]; } Base;
INL void fo_base_integrate(PRIV Base *B, const PRIV V *R, const PRIV V *vb, const PRIV V *a0, V dts)
{
    /* classical acceleration of the trunk origin, body coords: a_lin + R^T g + w x v_b */
    V wv[3];
    cross3(B->w, vb, wv);
    V al[3];
    UNR for (int i = 0; i < 3; i++) al[i] = a0[3 + i] + R[6 + i] * VS(G_GRAV) + wv[i];
    UNR for (int i = 0; i < 3; i++) B->v[i] += dts * (R[3 * i] * al[0] + R[3 * i + 1] * al[1] + R[3 * i + 2] * al[2]);
    UNR for (int i = 0; i < 3; i++) B->w[i] += dts * a0[i];
    UNR for (int i = 0; i < 3; i++) B->p[i] += dts * B->v[i];
    quat_integrate(B->q, B->w, dts);
}
INL void fo_base_frame(const PRIV Base *B, PRIV V *R, PRIV V *v0)
{
    quat2mat(B->q, R);
    v0[0] = B->w[0]; v0[1] = B->w[1]; v0[2] = B->w[2];
    UNR for (int i = 0; i < 3; i++) v0[3 + i] = R[i] * B->v[0] + R[3 + i] * B->v[1] + R[6 + i] * B->v[2];
}
/* joint target of joint k (hip, thigh, calf) from the action a (clipped to [-1, 1]) */
INL V fo_target(CP float *P, int k, V a)
{
    a = VMIN(VMAX(a, VS(-1)), VS(1));
    V lo = VS(k == 0 ? PRM(GP_JLO0) : (k == 1 ? PRM(GP_JLO1) : PRM(GP_JLO2)));
    V hi = VS(k == 0 ? PRM(GP_JHI0) : (k == 1 ? PRM(GP_JHI1) : PRM(GP_JHI2)));
    return lo + (a + VS(1)) * VS(0.5) * (hi - lo);
}

/* ------------------------------------------------------------------ full-order reward (dial_go1._reward), per tick */
INL V fo_reward_leg(int L, CP float *P, MAPT maps, const PRIV V *foot, V t)
{
    H4 hh = hmap(maps, P, foot[0], foot[1]);
#if defined(GMPC_TRACE)
    /* L = -1: the lane's own leg (GPU blocks); L >= 0: that leg's phase parameter (k1-opt2 CPU blocks) */
    V phs = L < 0 ? tin("PHS") : PRM(GP_PH0 + L);
#else
    V phs = VS(L == 0 ? PRM(GP_PH0) : (L == 1 ? PRM(GP_PH1) : (L == 2 ? PRM(GP_PH2) : PRM(GP_PH3))));
#endif
    V ph = t * VS(PRM(GP_GFREQ)) - phs;
    ph = ph - VFLOOR(ph);
    V duty = VS(PRM(GP_DUTY));
    V sp = VSEL(ph >= duty, (ph - duty) / (VS(1) - duty), VS(0));
    V sn, cs;
    sincos_v(VS(3.1415926535897931) * sp, &sn, &cs);
    V zt = VS(PRM(GP_AMP)) * sn;
    V zf = foot[2] - VS(G_FOOT_R) - hh.x;
    V e = (zt - zf) * VS(20);
    V r = -VS(PRM(GP_WGAIT)) * e * e;
    r -= VS(PRM(GP_WFH)) * VSEL(zf < VS(0.02), hh.w, VS(0));
    return r;
}
/* the filled-map height under hip L (one lookup; the GPU lanes each look up their own hip and share the sum) */
INL V fo_hip_filled(int L, CP float *P, MAPT mapb, const PRIV Base *B)
{
    V R[9], b[13];
    quat2mat(B->q, R);
    legp(L, 0, b);
    V hx = B->p[0] + R[0] * b[0] + R[1] * b[1] + R[2] * b[2];
    V hy = B->p[1] + R[3] * b[0] + R[4] * b[1] + R[5] * b[2];
    return hmap(mapb, P, hx, hy).x;
}
INL V fo_reward_base_h(CP float *P, const PRIV Base *B, V hsum);
INL V fo_reward_base(CP float *P, MAPT mapb, const PRIV Base *B)
{
    V hsum = VS(0);
    UNR for (int L = 0; L < 4; L++) hsum += fo_hip_filled(L, P, mapb, B);
    return fo_reward_base_h(P, B, hsum);
}
INL V fo_reward_base_h(CP float *P, const PRIV Base *B, V hsum)
{
    V R[9];
    quat2mat(B->q, R);
    V up = R[8];
    V rup = -((VS(1) - up) * (VS(1) - up) + R[2] * R[2] + R[5] * R[5]);
    V hc = VS(PRM(GP_HC)), hs = VS(PRM(GP_HS));
    V dy = atan2_v(hc * R[3] - hs * R[0], hc * R[0] + hs * R[3]);
    V vbx = R[0] * B->v[0] + R[3] * B->v[1] + R[6] * B->v[2];
    V vby = R[1] * B->v[0] + R[4] * B->v[1] + R[7] * B->v[2];
    V rvel = -((vbx - VS(PRM(GP_VX))) * (vbx - VS(PRM(GP_VX))) + vby * vby);
    V rw = -(B->w[2] - VS(PRM(GP_WZ))) * (B->w[2] - VS(PRM(GP_WZ)));
    V dz = B->p[2] - VS(0.25) * hsum - VS(PRM(GP_HBODY));
    return VS(PRM(GP_WUP)) * rup - VS(PRM(GP_WYAW)) * dy * dy + VS(PRM(GP_WVEL)) * rvel + VS(PRM(GP_WW)) * rw - VS(PRM(GP_WH)) * dz * dz;
}
/* foot centre (world) of leg L at the current state, for the reward */
INL void fo_foot_world(int L, const PRIV V *R, const PRIV V *pb, const PRIV V *q, PRIV V *foot)
{
    V c[3], s[3], b0[13], b1[13], b2[13];
    UNR for (int k = 0; k < 3; k++) sincos_v(q[k], &s[k], &c[k]);
    legp(L, 0, b0); legp(L, 1, b1); legp(L, 2, b2);
    /* in hip coords: thigh origin b1, calf origin b1 + Ry(q1) b2, foot + Ry(q1 + q2) (0, 0, fz) */
    V fz = VS(G_FOOT_Z);
    V c12 = c[1] * c[2] - s[1] * s[2], s12 = s[1] * c[2] + c[1] * s[2];
    V x = b1[0] + c[1] * b2[0] + s[1] * b2[2] + s12 * fz;
    V y = b1[1] + b2[1];
    V z = b1[2] - s[1] * b2[0] + c[1] * b2[2] + c12 * fz;
    /* hip -> trunk: Rx(q0), + b0 */
    V hx = x + b0[0], hy = c[0] * y - s[0] * z + b0[1], hz = s[0] * y + c[0] * z + b0[2];
    UNR for (int i = 0; i < 3; i++) foot[i] = pb[i] + R[3 * i] * hx + R[3 * i + 1] * hy + R[3 * i + 2] * hz;
}

/* ------------------------------------------------------------------ round-1 reward (GP_COSTV1 > 0; loco-hybrid dial_go1 _reward
 * round 1, ported from the controller's gmpc_patch/gmpc_costv1.h, commit 047b6e1): roll-only upright; per-hip trunk height over
 * the 0.2 m max-filtered map; swing target above the filtered map; clearance GP_WCLR (default 400) sum max(h + r - z, 0)^2 over the head, the
 * 4 trunk-bottom corners, the 4 knees and the 4 mid-calves. Split per leg (GPU lanes) + base; fo_reward_v1 = base + 4 legs. */
INL V leg_phase(int L, CP float *P)
{
#if defined(GMPC_TRACE)
    (void)P;
    return L < 0 ? tin("PHS") : PRM(GP_PH0 + L);     /* L >= 0: k1-opt2 CPU blocks */
#else
    return VS(L == 0 ? PRM(GP_PH0) : (L == 1 ? PRM(GP_PH1) : (L == 2 ? PRM(GP_PH2) : PRM(GP_PH3))));
#endif
}
INL void fo_knee_foot_world(int L, const PRIV V *R, const PRIV V *pb, const PRIV V *q, PRIV V *knee, PRIV V *foot)
{
    V c[3], s[3], b0[13], b1[13], b2[13];
    UNR for (int k = 0; k < 3; k++) sincos_v(q[k], &s[k], &c[k]);
    legp(L, 0, b0); legp(L, 1, b1); legp(L, 2, b2);
    V fz = VS(G_FOOT_Z);
    V c12 = c[1] * c[2] - s[1] * s[2], s12 = s[1] * c[2] + c[1] * s[2];
    V kx = b1[0] + c[1] * b2[0] + s[1] * b2[2], ky = b1[1] + b2[1], kz = b1[2] - s[1] * b2[0] + c[1] * b2[2];
    V fx = kx + s12 * fz, fy = ky, fzz = kz + c12 * fz;
    V hx = kx + b0[0], hy = c[0] * ky - s[0] * kz + b0[1], hz = s[0] * ky + c[0] * kz + b0[2];
    UNR for (int i = 0; i < 3; i++) knee[i] = pb[i] + R[3 * i] * hx + R[3 * i + 1] * hy + R[3 * i + 2] * hz;
    hx = fx + b0[0]; hy = c[0] * fy - s[0] * fzz + b0[1]; hz = s[0] * fy + c[0] * fzz + b0[2];
    UNR for (int i = 0; i < 3; i++) foot[i] = pb[i] + R[3 * i] * hx + R[3 * i + 1] * hy + R[3 * i + 2] * hz;
}
INL V clr_pen(CP float *P, MAPT maps, V x, V y, V z, V r)
{
    H4 h = hmap(maps, P, x, y);
    V p = VMAX(h.x + r - z, VS(0));
    return p * p;
}
INL V fo_reward_v1_leg(int L, CP float *P, MAPT maps, MAPT mapb, const PRIV Base *B, const PRIV V *q, V t)
{
    V R[9], b[13];
    quat2mat(B->q, R);
    legp(L, 0, b);
    V hx = B->p[0] + R[0] * b[0] + R[1] * b[1] + R[2] * b[2];
    V hy = B->p[1] + R[3] * b[0] + R[4] * b[1] + R[5] * b[2];
    V hz = B->p[2] + R[6] * b[0] + R[7] * b[1] + R[8] * b[2];
    V dz = hz - hmap(mapb, P, hx, hy).x - VS(PRM(GP_HBODY));
    V knee[3], foot[3];
    fo_knee_foot_world(L, R, B->p, q, knee, foot);
    H4 ha = hmap(maps, P, foot[0], foot[1]);
    V hff = hmap(mapb, P, foot[0], foot[1]).x;
    V ph = t * VS(PRM(GP_GFREQ)) - leg_phase(L, P);
    ph = ph - VFLOOR(ph);
    V duty = VS(PRM(GP_DUTY));
    V swing = VSEL(ph >= duty, VS(1), VS(0));
    V sp = VSEL(ph >= duty, (ph - duty) / (VS(1) - duty), VS(0));
    V sn, cs;
    sincos_v(VS(3.1415926535897931) * sp, &sn, &cs);
    V zt = swing * (hff - ha.x) + VS(PRM(GP_AMP)) * sn;
    V zf = foot[2] - VS(G_FOOT_R) - ha.x;
    V e = (zt - zf) * VS(20);
    V r = -VS(PRM(GP_WGAIT)) * e * e - VS(PRM(GP_WFH)) * VSEL(zf < VS(0.02), ha.w, VS(0));
    V clr = clr_pen(P, maps, knee[0], knee[1], knee[2], VS(0.03))
          + clr_pen(P, maps, VS(0.5) * (knee[0] + foot[0]), VS(0.5) * (knee[1] + foot[1]), VS(0.5) * (knee[2] + foot[2]), VS(0.02));
    return r - VS(PRM(GP_WH)) * VS(0.25) * dz * dz - VS(PRM(GP_WCLR)) * clr;
}
INL V fo_reward_v1_base(CP float *P, MAPT maps, const PRIV Base *B)
{
    V R[9];
    quat2mat(B->q, R);
    V rup = -(R[7] * R[7]);
    V hc = VS(PRM(GP_HC)), hs = VS(PRM(GP_HS));
    V dy = atan2_v(hc * R[3] - hs * R[0], hc * R[0] + hs * R[3]);
    V vbx = R[0] * B->v[0] + R[3] * B->v[1] + R[6] * B->v[2];
    V vby = R[1] * B->v[0] + R[4] * B->v[1] + R[7] * B->v[2];
    V rvel = -((vbx - VS(PRM(GP_VX))) * (vbx - VS(PRM(GP_VX))) + vby * vby);
    V rw = -(B->w[2] - VS(PRM(GP_WZ))) * (B->w[2] - VS(PRM(GP_WZ)));
    /* head (0.24, 0, 0) r 0.06; trunk-bottom corners (+-0.13, +-0.09, -0.05) r 0.01 */
    const PT bp[5][4] = {{0.24, 0, 0, 0.06}, {0.13, 0.09, -0.05, 0.01}, {0.13, -0.09, -0.05, 0.01}, {-0.13, 0.09, -0.05, 0.01}, {-0.13, -0.09, -0.05, 0.01}};
    V clr = VS(0);
    UNR for (int i = 0; i < 5; i++) {
        V x = B->p[0] + R[0] * VS(bp[i][0]) + R[1] * VS(bp[i][1]) + R[2] * VS(bp[i][2]);
        V y = B->p[1] + R[3] * VS(bp[i][0]) + R[4] * VS(bp[i][1]) + R[5] * VS(bp[i][2]);
        V z = B->p[2] + R[6] * VS(bp[i][0]) + R[7] * VS(bp[i][1]) + R[8] * VS(bp[i][2]);
        clr += clr_pen(P, maps, x, y, z, VS(bp[i][3]));
    }
    return VS(PRM(GP_WUP)) * rup - VS(PRM(GP_WYAW)) * dy * dy + VS(PRM(GP_WVEL)) * rvel + VS(PRM(GP_WW)) * rw - VS(PRM(GP_WCLR)) * clr;
}
INL V fo_reward_v1(CP float *P, MAPT maps, MAPT mapb, const PRIV Base *B, const PRIV V *q, V t)
{
    V r = fo_reward_v1_base(P, maps, B);
    UNR for (int L = 0; L < 4; L++) r += fo_reward_v1_leg(L, P, maps, mapb, B, q + 3 * L, t);
    return r;
}

/* ------------------------------------------------------------------ SRBD (rung A) */
typedef struct { V p[3], q[4], v[3], w[3]; } Srb;
/* one tick: forces f[12] (world, already clipped / gated), feet pf[12] (world, this tick) */
INL void srbd_step(CP float *P, PRIV Srb *S, const PRIV V *f, const PRIV V *pf, V dt)
{
    V R[9];
    quat2mat(S->q, R);
    V F[3] = {VS(0), VS(0), VS(0)}, T[3] = {VS(0), VS(0), VS(0)};
    UNR for (int i = 0; i < 4; i++) {
        V r[3] = {pf[3 * i] - S->p[0], pf[3 * i + 1] - S->p[1], pf[3 * i + 2] - S->p[2]}, t[3];
        cross3(r, f + 3 * i, t);
        UNR for (int j = 0; j < 3; j++) { F[j] += f[3 * i + j]; T[j] += t[j]; }
    }
    /* body-frame torque, w x I w */
    V tb[3], Iw[3], wIw[3];
    UNR for (int i = 0; i < 3; i++) tb[i] = R[i] * T[0] + R[3 + i] * T[1] + R[6 + i] * T[2];
    V a = VS(PRM(GP_SI0)), b = VS(PRM(GP_SI1)), c = VS(PRM(GP_SI2)), d = VS(PRM(GP_SI3)), e = VS(PRM(GP_SI4)), g = VS(PRM(GP_SI5));
    Iw[0] = a * S->w[0] + d * S->w[1] + e * S->w[2];
    Iw[1] = d * S->w[0] + b * S->w[1] + g * S->w[2];
    Iw[2] = e * S->w[0] + g * S->w[1] + c * S->w[2];
    cross3(S->w, Iw, wIw);
    V rhs[3] = {tb[0] - wIw[0], tb[1] - wIw[1], tb[2] - wIw[2]};
    /* I^-1 rhs (symmetric 3x3, adjugate) */
    V A0 = b * c - g * g, A1 = a * c - e * e, A2 = a * b - d * d, A3 = e * g - d * c, A4 = d * g - b * e, A5 = d * e - a * g;
    V di = VS(1) / (a * A0 + d * A3 + e * A4);
    V wd[3] = {(A0 * rhs[0] + A3 * rhs[1] + A4 * rhs[2]) * di, (A3 * rhs[0] + A1 * rhs[1] + A5 * rhs[2]) * di, (A4 * rhs[0] + A5 * rhs[1] + A2 * rhs[2]) * di};
    V im = VS(1.0 / PRM(GP_SMASS));
    UNR for (int i = 0; i < 3; i++) S->v[i] += dt * F[i] * im;
    S->v[2] += dt * VS(G_GRAV);
    UNR for (int i = 0; i < 3; i++) S->w[i] += dt * wd[i];
    UNR for (int i = 0; i < 3; i++) S->p[i] += dt * S->v[i];
    quat_integrate(S->q, S->w, dt);
}
/* clip one foot's force to the friction pyramid and [0, fzmax], gated by contact */
INL void srbd_clip(CP float *P, PRIV V *f, V con)
{
    V fz = VMIN(VMAX(f[2], VS(0)), VS(PRM(GP_SFZMAX)));
    V lim = VS(PRM(GP_MU)) * fz;
    f[0] = con * VMIN(VMAX(f[0], -lim), lim);
    f[1] = con * VMIN(VMAX(f[1], -lim), lim);
    f[2] = con * fz;
}
INL V srbd_reward(CP float *P, const PRIV Srb *S, const PRIV V *f)
{
    V R[9];
    quat2mat(S->q, R);
    V dz = S->p[2] - VS(PRM(GP_SZREF));
    V vbx = R[0] * S->v[0] + R[3] * S->v[1] + R[6] * S->v[2];
    V vby = R[1] * S->v[0] + R[4] * S->v[1] + R[7] * S->v[2];
    V hc = VS(PRM(GP_HC)), hs = VS(PRM(GP_HS));
    V dy = atan2_v(hc * R[3] - hs * R[0], hc * R[0] + hs * R[3]);
    V ex = vbx - VS(PRM(GP_VX)), ey = vby - VS(PRM(GP_SVY));
    V c = VS(PRM(GP_SQZ)) * dz * dz + VS(PRM(GP_SQV)) * (ex * ex + ey * ey) + VS(PRM(GP_SQVZ)) * S->v[2] * S->v[2]
        + VS(PRM(GP_SQRP)) * (R[2] * R[2] + R[5] * R[5] + (VS(1) - R[8]) * (VS(1) - R[8])) + VS(PRM(GP_SQYAW)) * dy * dy
        + VS(PRM(GP_SQW)) * (S->w[0] * S->w[0] + S->w[1] * S->w[1]) + VS(PRM(GP_SQWZ)) * (S->w[2] - VS(PRM(GP_WZ))) * (S->w[2] - VS(PRM(GP_WZ)));
    V fr = VS(0);
    UNR for (int i = 0; i < 12; i++) fr += f[i] * f[i];
    return -(c + VS(PRM(GP_SRF)) * fr);
}

/* ------------------------------------------------------------------ noise: counter hash + Box-Muller (same on every build) */
INL unsigned gm_hash(unsigned x)
{
    x ^= x >> 16; x *= 0x7feb352du; x ^= x >> 15; x *= 0x846ca68bu; x ^= x >> 16;
    return x;
}
/* standard normal for (seed, iteration, sample, index within the sample) */
INL float gm_normal(unsigned seed, unsigned it, unsigned n, unsigned j)
{
    unsigned key = gm_hash(seed ^ gm_hash(it * 0x9e3779b9u + 0x632be5abu));
    unsigned c = gm_hash(n * 0x85ebca6bu ^ key) + j * 2u;
    unsigned h1 = gm_hash(c ^ key), h2 = gm_hash((c + 1u) ^ (key * 0xc2b2ae35u));
    float u1 = ((float)(h1 >> 8) + 0.5f) * (1.0f / 16777216.0f);
    float u2 = (float)(h2 >> 8) * (1.0f / 16777216.0f);
#ifdef __OPENCL_VERSION__
    return sqrt(-2.0f * log(u1)) * cos(6.283185307179586f * u2);
#else
    return sqrtf(-2.0f * logf(u1)) * cosf(6.283185307179586f * u2);
#endif
}
/* ------------------------------------------------------------------ gmpc-efficient energy cost (opt-in, GP_WTAU / GP_WPOS > 0;
 * 0 = off, default, byte-identical): per physics substep, units of 100 W. tau = the actuator's clipped PD torque at the substep's
 * start state (the explicit part of fo_leg_phase1's torque); copper loss R/Kt^2 (tau / (G eta_g))^2 with R/Kt^2 = 25 W/(N m)^2
 * motor side, G 6.33 (hip, thigh) / 9.495 (calf), eta_g 0.95 (loco-energy energy.py Go1Params); positive mechanical power
 * max(tau qd, 0). The backends subtract (sum over substeps) / nsub from each tick's reward. CPU backend and scalar reference only. */
INL V fo_energy(CP float *P, const PRIV V *tgt, const PRIV V *q, const PRIV V *qd)
{
    V cu = VS(0), pp = VS(0);
    UNR for (int i = 0; i < 12; i++) {
        CP PT *a = G_ACT + 4 * (i % 3);
        V tau = VS(a[0]) * (tgt[i] - q[i]) - VS(a[1]) * qd[i];
        tau = VMAX(VMIN(tau, VS(a[2])), VS(-a[2]));
        cu += VS(i % 3 == 2 ? 0.30725776f : 0.69132996f) * tau * tau;
        pp += VMAX(tau * qd[i], VS(0));
    }
    return VS(0.01f) * (VS(PRM(GP_WTAU)) * cu + VS(PRM(GP_WPOS)) * pp);
}
#endif
