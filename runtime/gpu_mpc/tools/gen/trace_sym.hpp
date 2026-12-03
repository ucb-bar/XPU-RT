/* trace_sym.hpp: symbolic scalar for tracing gmpc_model.h (C++). Every operation appends a node to a hash-consed DAG
 * (common subexpressions shared, constants folded, x*1 / x+0 / x*0 simplified); trace.cc emits the DAG as straight-line
 * OpenCL C. The Adreno compiler keeps arrays in private memory even with constant indices; named scalars stay in
 * registers, so the GPU kernels are built from these emitted blocks. */
#pragma once
#include <cmath>
#include <map>
#include <string>
#include <tuple>
#include <vector>

struct TNode { char op; int a, b, c; double v; std::string s; };
extern std::vector<TNode> g_nodes;
int tmk(char op, int a = -1, int b = -1, int c = -1, double v = 0, const std::string &s = "");
int tconst(double v);

struct Sym {
    int id;
    Sym() : id(tconst(0)) {}
    Sym(double x) : id(tconst(x)) {}
    Sym(float x) : id(tconst(x)) {}
    Sym(int x) : id(tconst(x)) {}
    static Sym of(int i) { Sym s; s.id = i; return s; }
};
struct SymB { int id; };

inline Sym operator+(Sym a, Sym b) { return Sym::of(tmk('+', a.id, b.id)); }
inline Sym operator-(Sym a, Sym b) { return Sym::of(tmk('-', a.id, b.id)); }
inline Sym operator*(Sym a, Sym b) { return Sym::of(tmk('*', a.id, b.id)); }
inline Sym operator/(Sym a, Sym b) { return Sym::of(tmk('/', a.id, b.id)); }
inline Sym operator-(Sym a) { return Sym::of(tmk('n', a.id)); }
inline Sym &operator+=(Sym &a, Sym b) { a = a + b; return a; }
inline Sym &operator-=(Sym &a, Sym b) { a = a - b; return a; }
inline Sym &operator*=(Sym &a, Sym b) { a = a * b; return a; }
inline SymB operator<(Sym a, Sym b) { return SymB{tmk('<', a.id, b.id)}; }
inline SymB operator>(Sym a, Sym b) { return SymB{tmk('<', b.id, a.id)}; }
inline SymB operator<=(Sym a, Sym b) { return SymB{tmk('l', a.id, b.id)}; }
inline SymB operator>=(Sym a, Sym b) { return SymB{tmk('l', b.id, a.id)}; }
inline SymB operator&(SymB a, SymB b) { return SymB{tmk('&', a.id, b.id)}; }
inline Sym tsel(SymB c, Sym a, Sym b) { return Sym::of(tmk('?', c.id, a.id, b.id)); }
inline Sym tsqrt(Sym a) { return Sym::of(tmk('q', a.id)); }
inline Sym tmax(Sym a, Sym b) { return Sym::of(tmk('M', a.id, b.id)); }
inline Sym tmin(Sym a, Sym b) { return Sym::of(tmk('m', a.id, b.id)); }
inline Sym tfloor(Sym a) { return Sym::of(tmk('f', a.id)); }
inline Sym tabs(Sym a) { return Sym::of(tmk('a', a.id)); }
inline Sym tin(const std::string &name) { return Sym::of(tmk('i', -1, -1, -1, 0, name)); }
inline Sym tprm(int i) { return tin("PRMV_" + std::to_string(i)); }
