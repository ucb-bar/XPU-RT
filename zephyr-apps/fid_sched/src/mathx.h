/* Scalar type + deterministic math for the minimal racing pipeline.
 * real = float (deployed numerics; polynomial sin/cos/atan2/acos/exp built from + - * / sqrt only, so the host build and
 * the RISC-V builds give identical bits) or double (-DREAL_DOUBLE: logic check against the float64 Python reference,
 * host libm). */
#ifndef MATHX_H
#define MATHX_H
#include <math.h>
#ifdef REAL_DOUBLE
typedef double real;
#define R(x) (x)
static inline real x_sqrt(real x) { return sqrt(x); }
static inline real x_sin(real x) { return sin(x); }
static inline real x_cos(real x) { return cos(x); }
static inline real x_atan2(real y, real x) { return atan2(y, x); }
static inline real x_acos(real x) { return acos(x); }
static inline real x_exp(real x) { return exp(x); }
static inline real x_rint(real x) { return nearbyint(x); }
#else
typedef float real;
#define R(x) ((float)(x))
static inline float x_sqrt(float x) { return sqrtf(x); }
static inline float x_reduce(float x)   /* to [-pi, pi] */
{
	float kf = x * 0.159154943f;
	int k = (int)(kf + (kf >= 0.0f ? 0.5f : -0.5f));
	float fk = (float)k;
	return (x - fk * 6.28125f) - fk * 1.9353071795864769e-3f;
}
static inline float x_sin(float x)
{
	float r = x_reduce(x);
	if (r > 1.57079633f) r = 3.14159265f - r; else if (r < -1.57079633f) r = -3.14159265f - r;
	float r2 = r * r, p = -2.39e-8f;
	p = p * r2 + 2.7526e-6f; p = p * r2 - 1.98409e-4f; p = p * r2 + 8.3333315e-3f; p = p * r2 - 1.66666667e-1f;
	return r + r * r2 * p;
}
static inline float x_cos(float x) { return x_sin(x + 1.57079633f); }
static inline float x_acos(float x)   /* A&S 4.4.46, |err| < 2e-8 */
{
	int neg = x < 0.0f; float a = neg ? -x : x; if (a > 1.0f) a = 1.0f;
	float p = -0.0012624911f;
	p = p * a + 0.0066700901f; p = p * a - 0.0170881256f; p = p * a + 0.0308918810f; p = p * a - 0.0501743046f;
	p = p * a + 0.0889789874f; p = p * a - 0.2145988016f; p = p * a + 1.5707963050f;
	float r = sqrtf(1.0f - a) * p;
	return neg ? 3.14159265f - r : r;
}
static inline float x_atan(float z)   /* |z| <= 1: minimax odd polynomial, |err| ~1e-7 */
{
	float z2 = z * z, p = -0.0040540580f;
	p = p * z2 + 0.0218612288f; p = p * z2 - 0.0559098861f; p = p * z2 + 0.0964200441f; p = p * z2 - 0.1390853351f;
	p = p * z2 + 0.1994653599f; p = p * z2 - 0.3332985605f;
	return z + z * z2 * p;
}
static inline float x_atan2(float y, float x)
{
	float ax = x < 0 ? -x : x, ay = y < 0 ? -y : y;
	if (ax == 0.0f && ay == 0.0f) return 0.0f;
	float r = ay <= ax ? x_atan(ay / ax) : 1.57079633f - x_atan(ax / ay);
	if (x < 0) r = 3.14159265f - r;
	return y < 0 ? -r : r;
}
static inline float x_exp(float x)   /* range reduction by ln2, degree-6 polynomial, scale by 2^k via bits */
{
	if (x < -87.0f) return 0.0f;
	if (x > 88.0f) x = 88.0f;
	float kf = x * 1.44269504f;
	int k = (int)(kf + (kf >= 0.0f ? 0.5f : -0.5f));
	float r = (x - (float)k * 0.693145752f) - (float)k * 1.42860677e-6f;
	float p = 1.0f / 720.0f;
	p = p * r + 1.0f / 120.0f; p = p * r + 1.0f / 24.0f; p = p * r + 1.0f / 6.0f; p = p * r + 0.5f; p = p * r + 1.0f; p = p * r + 1.0f;
	union { float f; unsigned int u; } s; s.u = (unsigned int)(k + 127) << 23;
	return p * s.f;
}
static inline float x_rint(float x)   /* round half to even, as numpy rint (|x| < 2^22) */
{
	float f = (float)(int)x; if (x < 0 && f != x) f -= 1.0f;   /* floor */
	float d = x - f;
	if (d > 0.5f) return f + 1.0f;
	if (d < 0.5f) return f;
	return ((int)f & 1) ? f + 1.0f : f;
}
#endif
static inline real x_hypot(real a, real b) { return x_sqrt(a * a + b * b); }
static inline real x_wrap(real a)   /* (a + pi) mod 2pi - pi, python semantics for |a| < 4pi */
{
	const real PI = R(3.14159265358979323846), TPI = R(6.28318530717958647692);
	real b = a + PI;
	while (b < 0) b += TPI;
	while (b >= TPI) b -= TPI;
	return b - PI;
}
#endif
