// trace_rvv.cc (k1-opt2): emit the full-order model's CPU rollout blocks as straight-line RVV C (src/gmpc_genrvv.h) by
// tracing gmpc_model.h with the symbolic scalar of trace.cc. Eight samples per vector register: V is the fixed-length
// RVV type of the GMPC_RVVF build (gmpc_model.h), so every value is a named register variable (no arrays to spill
// through), comparisons are RVV masks (vbool32_t) feeding vmerge directly, and values that depend only on parameters
// and the leg signs stay scalar (vector-scalar .vf forms, computed once per call).
//   gen_pre   base frame R, v0 of the trunk and its own articulated inertia / bias (fo_base_frame, fo_trunk_init)
//   gen_p1    one leg, phase 1 (fo_leg_phase1 with the leg's mirror signs SX / SY as scalar inputs, as the GPU lanes);
//             adds the leg's trunk contribution to IA / pA (legs in order 0..3, as fo_group) and writes its ABA terms W
//   gen_post  trunk solve, phase 2 of the four legs, base integration, joint update (one physics substep's tail)
//   gen_rw1   round-1 reward of a tick (fo_reward_v1, legs 0..3);  gen_rw0  round-0 reward (fo_reward_base + legs)
// Every block keeps the model's operations; GCC contracts a * b + c as in the generic-vector build, but not always on the
// same pairs, so the plans agree with the generic build to the fp32 floor, not bit for bit (validated with the fp64
// replica, scripts/check_plan.py). Build: make genrvv (needs g++); usage: build/trace_rvv [order] > src/gmpc_genrvv.h
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <set>
#include <sstream>
#define GMPC_TRACE_SINCOS          /* sincos_v as an opaque node: g_sincos (integer quadrant) in the emitted code */
#include "gmpc_model.h"

std::vector<TNode> g_nodes;
static std::map<std::tuple<char, int, int, int, double, std::string>, int> g_hash;

static bool isc(int i, double *v = nullptr) { if (i >= 0 && g_nodes[i].op == 'k') { if (v) *v = g_nodes[i].v; return true; } return false; }

int tconst(double v)
{
    v = (double)(float)v;
    auto key = std::make_tuple('k', -1, -1, -1, v, std::string());
    auto it = g_hash.find(key);
    if (it != g_hash.end()) return it->second;
    g_nodes.push_back({'k', -1, -1, -1, v, ""});
    return g_hash[key] = (int)g_nodes.size() - 1;
}

int tmk(char op, int a, int b, int c, double v, const std::string &s)     // as trace.cc
{
    double x, y;
    bool ca = isc(a, &x), cb = isc(b, &y);
    switch (op) {
    case '+': if (ca && cb) return tconst(x + y); if (ca && x == 0) return b; if (cb && y == 0) return a; break;
    case '-': if (ca && cb) return tconst(x - y); if (cb && y == 0) return a; if (ca && x == 0) return tmk('n', b); break;
    case '*': if (ca && cb) return tconst(x * y); if ((ca && x == 0) || (cb && y == 0)) return tconst(0);
              if (ca && x == 1) return b; if (cb && y == 1) return a; if (ca && x == -1) return tmk('n', b); if (cb && y == -1) return tmk('n', a); break;
    case '/': if (ca && cb) return tconst(x / y); if (cb && y == 1) return a; break;
    case 'n': if (ca) return tconst(-x); if (g_nodes[a].op == 'n') return g_nodes[a].a; break;
    case 'q': if (ca) return tconst(std::sqrt(x)); break;
    case 'M': if (ca && cb) return tconst(x > y ? x : y); break;
    case 'm': if (ca && cb) return tconst(x < y ? x : y); break;
    case 'f': if (ca) return tconst(std::floor(x)); break;
    case 'a': if (ca) return tconst(std::fabs(x)); break;
    case '<': if (ca && cb) return tconst(x < y ? 1 : 0); break;
    case 'l': if (ca && cb) return tconst(x <= y ? 1 : 0); break;
    case '?': { double cc; if (isc(a, &cc)) return cc != 0 ? b : c; if (b == c) return b; break; }
    }
    if ((op == '+' || op == '*') && a > b) std::swap(a, b);
    auto key = std::make_tuple(op, a, b, c, v, s);
    auto it = g_hash.find(key);
    if (it != g_hash.end()) return it->second;
    g_nodes.push_back({op, a, b, c, v, s});
    return g_hash[key] = (int)g_nodes.size() - 1;
}

H4 hmap(MAPT m, CP float *P, V x, V y)
{
    (void)P;
    int h = tmk('H', x.id, y.id, m);
    H4 r;
    r.x = Sym::of(tmk('e', h, -1, -1, 0)); r.y = Sym::of(tmk('e', h, -1, -1, 1));
    r.z = Sym::of(tmk('e', h, -1, -1, 2)); r.w = Sym::of(tmk('e', h, -1, -1, 3));
    return r;
}

void sincos_v(V x, V *s, V *c)
{
    int h = tmk('S', x.id);
    *s = Sym::of(tmk('E', h, -1, -1, 0)); *c = Sym::of(tmk('E', h, -1, -1, 1));
}

// ---- RVV emitter
static int g_cap = 24;          // order 4: live vector values before the schedule prefers freeing nodes
static int g_order = 0;          // 0 trace order, 3 register-minimising list schedule (as trace.cc)
static std::set<std::string> g_scalar_in;     // scalar inputs (function parameters / P[i])
enum Kind { KS, KV, KM, KI };    // scalar float, vector, mask (vbool32_t), scalar int (condition)
static std::vector<Kind> g_kind;

static Kind kind(int i)
{
    const TNode &n = g_nodes[i];
    if (n.op == 'k') return KS;
    if (n.op == 'i') return g_scalar_in.count(n.s) || n.s.rfind("PRMV_", 0) == 0 ? KS : KV;
    if (n.op == 'e' || n.op == 'E' || n.op == 'S') return KV;
    return g_kind[i];
}
static std::string ref(int i)
{
    const TNode &n = g_nodes[i];
    char b[96];
    if (n.op == 'k') { snprintf(b, sizeof b, "%.9ef", n.v); return b; }
    if (n.op == 'i') return n.s.rfind("PRMV_", 0) == 0 ? "P[" + n.s.substr(5) + "]" : n.s;     /* parameters: the plan's P[] */
    if (n.op == 'e') { static const char *c = "xyzw"; snprintf(b, sizeof b, "h%d.%c", n.a, c[(int)n.v]); return b; }
    if (n.op == 'E') { snprintf(b, sizeof b, "%s%d", n.v == 0 ? "sn" : "cs", n.a); return b; }
    snprintf(b, sizeof b, "t%d", i);
    return b;
}
static std::string vref(int i) { return kind(i) == KS ? "GV(" + ref(i) + ")" : ref(i); }   // as a vector
static void mark(int i, std::vector<char> &u) { if (i < 0 || u[i]) return; u[i] = 1; mark(g_nodes[i].a, u); mark(g_nodes[i].b, u); if (g_nodes[i].op == '?') mark(g_nodes[i].c, u); }

struct Block { std::string sig; std::vector<std::pair<std::string, int>> out; std::string ret; };

// comparison a < b (op '<') or a <= b ('l') -> mask / int
static std::string cmp(char op, int a, int b, Kind &k)
{
    Kind ka = kind(a), kb = kind(b);
    const char *lt = op == '<' ? "lt" : "le", *gt = op == '<' ? "gt" : "ge";
    if (ka == KS && kb == KS) { k = KI; return ref(a) + (op == '<' ? " < " : " <= ") + ref(b); }
    k = KM;
    if (kb == KS) return std::string("__riscv_vmf") + lt + "_vf_f32m1_b32(" + ref(a) + ", " + ref(b) + ", 8)";
    if (ka == KS) return std::string("__riscv_vmf") + gt + "_vf_f32m1_b32(" + ref(b) + ", " + ref(a) + ", 8)";
    return std::string("__riscv_vmf") + lt + "_vv_f32m1_b32(" + ref(a) + ", " + ref(b) + ", 8)";
}
// m ? a : b for a mask m (vector result)
static std::string vsel(const std::string &m, int a, int b) { return "__riscv_vmerge_vvm_f32m1(" + vref(b) + ", " + vref(a) + ", " + m + ", 8)"; }

static void emit(const Block &B, int first)
{
    std::vector<char> used(g_nodes.size(), 0);
    for (auto &o : B.out) mark(o.second, used);
    g_kind.assign(g_nodes.size(), KS);
    std::vector<int> ord;
    for (size_t i = first; i < g_nodes.size(); i++) if (used[i]) ord.push_back((int)i);
    if (g_order == 3) {          // greedy register-minimising list schedule (trace.cc order 3)
        std::map<int, int> pos; for (size_t k = 0; k < ord.size(); k++) pos[ord[k]] = (int)k;
        std::vector<std::vector<int>> users(g_nodes.size());
        std::vector<int> nops_(g_nodes.size(), 0), remain(g_nodes.size(), 0);
        auto opnds = [&](int i) { const TNode &n = g_nodes[i]; std::vector<int> v;
            for (int a : {n.a, n.b, n.op == '?' ? n.c : -1}) if (a >= first && used[a] && g_nodes[a].op != 'k' && g_nodes[a].op != 'i') v.push_back(a);
            std::sort(v.begin(), v.end()); v.erase(std::unique(v.begin(), v.end()), v.end()); return v; };
        for (int i : ord) for (int a : opnds(i)) { users[a].push_back(i); nops_[i]++; }
        for (int i : ord) remain[i] = (int)users[i].size();
        std::vector<int> ready, out_;
        for (int i : ord) if (nops_[i] == 0) ready.push_back(i);
        while (!ready.empty()) {
            int best = -1, bs = -1000000000;
            for (size_t r = 0; r < ready.size(); r++) {
                int i = ready[r], sc = 0;
                for (int a : opnds(i)) if (remain[a] == 1) sc++;
                sc = sc * 65536 - pos[i];
                if (sc > bs) { bs = sc; best = (int)r; }
            }
            int i = ready[best]; ready.erase(ready.begin() + best); out_.push_back(i);
            for (int a : opnds(i)) remain[a]--;
            for (int u : users[i]) if (--nops_[u] == 0) ready.push_back(u);
        }
        ord = out_;
    }
    // kinds (operands precede their users in node order)
    std::vector<int> nuse(g_nodes.size(), 0);
    {
        std::vector<int> byid = ord; std::sort(byid.begin(), byid.end());
        for (int i : byid) {
            const TNode &n = g_nodes[i];
            for (int a : {n.a, n.b, n.op == '?' ? n.c : -1}) if (a >= 0 && !(n.op == 'H' && a == n.c)) nuse[a]++;
            if (n.op == 'e' || n.op == 'H' || n.op == 'E' || n.op == 'S') { g_kind[i] = KV; continue; }
            if (n.op == 'k' || n.op == 'i') continue;
            Kind ka = n.a >= 0 ? kind(n.a) : KS, kb = n.b >= 0 ? kind(n.b) : KS, k = (ka == KV || kb == KV) ? KV : KS;
            if (n.op == '<' || n.op == 'l') k = (ka == KS && kb == KS) ? KI : KM;
            else if (n.op == '&') k = (ka == KI && kb == KI) ? KI : KM;
            else if (n.op == 'n' || n.op == 'q' || n.op == 'f' || n.op == 'a') k = ka;
            else if (n.op == '?') k = (kind(n.a) == KM || kind(n.b) == KV || kind(n.c) == KV) ? KV : KS;
            g_kind[i] = k;
        }
        for (auto &o : B.out) nuse[o.second] += 100;          // outputs: never fused away
    }
    // multiply-add contraction (the generator's own, as -ffp-contract=fast would: the left product of a sum first)
    std::vector<int> fused(g_nodes.size(), -1);   // mul -> its consumer
    std::vector<int> fma_of(g_nodes.size(), -1);  // consumer -> the fused mul
    auto fusable = [&](int m) { return m >= first && g_nodes[m].op == '*' && kind(m) == KV && nuse[m] == 1 && fused[m] < 0; };
    for (int i : ord) {
        const TNode &n = g_nodes[i];
        if ((n.op != '+' && n.op != '-') || kind(i) != KV) continue;
        int m = fusable(n.a) ? n.a : (fusable(n.b) ? n.b : -1);
        if (m >= 0 && n.a == n.b) m = -1;
        if (m >= 0) { fused[m] = i; fma_of[i] = m; }
    }
    auto vv = [&](const char *op, int a, int b) {        // vector op on (a, b), .vf form when one side is scalar
        Kind ka = kind(a), kb = kind(b);
        std::string o = op;
        if (ka == KV && kb == KV) return "__riscv_" + o + "_vv_f32m1(" + ref(a) + ", " + ref(b) + ", 8)";
        if (ka == KV) return "__riscv_" + o + "_vf_f32m1(" + ref(a) + ", " + ref(b) + ", 8)";
        /* scalar op vector: add / mul commute; sub / div reverse */
        if (o == "vfsub") return "__riscv_vfrsub_vf_f32m1(" + ref(b) + ", " + ref(a) + ", 8)";
        if (o == "vfdiv") return "__riscv_vfrdiv_vf_f32m1(" + ref(b) + ", " + ref(a) + ", 8)";
        return "__riscv_" + o + "_vf_f32m1(" + ref(b) + ", " + ref(a) + ", 8)";
    };
    auto fmaop = [&](const char *op, int acc, int m) {   // op(acc, ma, mb): vfmacc / vfnmsac / vfmsac
        int x = g_nodes[m].a, y = g_nodes[m].b;
        std::string o = op;
        if (kind(x) == KS) std::swap(x, y);
        if (kind(y) == KS) return "__riscv_" + o + "_vf_f32m1(" + vref(acc) + ", " + ref(y) + ", " + ref(x) + ", 8)";
        return "__riscv_" + o + "_vv_f32m1(" + vref(acc) + ", " + ref(x) + ", " + ref(y) + ", 8)";
    };
    if (g_order == 4) {          // latency-aware list schedule for the in-order X60 vector pipe, with a live-register cap
        // costs (cycles) from ubench/x60_vops{,2}: FP op issue 1 / latency 6; div, sqrt issue 38 / latency 46; compare 4;
        // merge 2; hmap ~ 16 gathers (48 issue, 60 latency); scalar ops co-issue (latency 4)
        auto isv = [&](int x) { Kind k = kind(x); return k == KV || k == KM; };
        auto lat = [&](int x, double &iss) { const TNode &n = g_nodes[x]; Kind k = kind(x);
            if (k == KS || k == KI) { iss = 0.25; return 4.0; }
            switch (n.op) { case 'q': case '/': iss = 38; return 46.0; case 'H': iss = 48; return 60.0; case '<': case 'l': iss = 4; return 5.0;
                case 'M': case 'm': case 'a': case '?': iss = 6; return 8.0; case 'f': iss = 17; return 21.0; case 'S': iss = 60; return 70.0; default: iss = 1; return 6.0; } };
        std::vector<int> sn;     // scheduled nodes
        for (int i : ord) { const TNode &n = g_nodes[i]; if (n.op == 'k' || n.op == 'i' || n.op == 'e' || n.op == 'E' || fused[i] >= 0) continue; sn.push_back(i); }
        auto deps = [&](int i) { std::vector<int> v; const TNode &n = g_nodes[i];
            std::vector<int> ops = {n.a, n.b, n.op == '?' ? n.c : -1};
            if (fma_of[i] >= 0) { int m = fma_of[i]; ops = {m == n.a ? n.b : n.a, g_nodes[m].a, g_nodes[m].b}; }
            for (int a : ops) { if (a < 0 || a < first) continue; if (g_nodes[a].op == 'e' || g_nodes[a].op == 'E') a = g_nodes[a].a;
                if (g_nodes[a].op == 'k' || g_nodes[a].op == 'i') continue; v.push_back(a); }
            std::sort(v.begin(), v.end()); v.erase(std::unique(v.begin(), v.end()), v.end()); return v; };
        std::map<int, std::vector<int>> users; std::map<int, int> nwait, remain; std::map<int, double> hgt, rdy;
        std::set<int> outs; for (auto &o : B.out) outs.insert(g_nodes[o.second].op == 'e' || g_nodes[o.second].op == 'E' ? g_nodes[o.second].a : o.second);
        for (int i : sn) { auto d = deps(i); nwait[i] = (int)d.size(); for (int a : d) users[a].push_back(i); }
        for (int i : sn) remain[i] = (int)users[i].size() + (outs.count(i) ? 1 : 0);
        for (int k = (int)sn.size() - 1; k >= 0; k--) { int i = sn[k]; double iss, l = lat(i, iss), h = 0; for (int u : users[i]) h = std::max(h, hgt[u]); hgt[i] = h + l; }
        std::vector<int> ready, out_; for (int i : sn) if (nwait[i] == 0) ready.push_back(i);
        double t = 0; int live = 0; const int CAP = g_cap;
        while (!ready.empty()) {
            int best = -1; double bs = 1e18;
            for (size_t r = 0; r < ready.size(); r++) {
                int i = ready[r]; double st = t; int frees = 0;
                for (int a : deps(i)) { st = std::max(st, rdy[a]); if (remain[a] == 1 && isv(a)) frees++; }
                int net = (isv(i) ? 1 : 0) - frees - (outs.count(i) && users[i].empty() ? 1 : 0);
                double sc = st * 1000 - hgt[i] + (live + net > CAP ? 1e9 * net : 0);
                if (sc < bs) { bs = sc; best = (int)r; }
            }
            int i = ready[best]; ready.erase(ready.begin() + best); out_.push_back(i);
            double st = t, iss; double l = lat(i, iss);
            for (int a : deps(i)) { st = std::max(st, rdy[a]); if (--remain[a] == 0 && isv(a)) live--; }
            rdy[i] = st + l; t = st + iss; if (isv(i)) live++;
            if (outs.count(i) && --remain[i] == 0 && isv(i)) live--;
            for (int u : users[i]) if (--nwait[u] == 0) ready.push_back(u);
        }
        std::vector<int> o2 = out_;
        for (int i : ord) if (std::find(o2.begin(), o2.end(), i) == o2.end()) o2.insert(o2.begin(), i);   /* k / i / e / fused: no code */
        ord = o2;
    }
    std::vector<std::string> st;
    std::vector<int> st_node;
    int nv = 0, ns = 0, nm = 0, nf = 0;
    for (int i : ord) {
        const TNode &n = g_nodes[i];
        if (n.op == 'k' || n.op == 'i' || n.op == 'e' || n.op == 'E' || fused[i] >= 0) continue;
        int a = n.a, b = n.b;
        Kind k = kind(i);
        std::string e;
        switch (n.op) {
        case 'S': st.push_back("    V sn" + std::to_string(i) + ", cs" + std::to_string(i) + "; g_sincos(" + vref(a) + ", &sn" + std::to_string(i) + ", &cs" + std::to_string(i) + ");"); st_node.push_back(i); continue;
        case 'H': st.push_back("    H4 h" + std::to_string(i) + " = hmap(" + (n.c ? "mapb" : "mapa") + ", P, " + vref(a) + ", " + vref(b) + ");"); st_node.push_back(i); continue;
        case '<': case 'l': { Kind kk; e = cmp(n.op, a, b, kk); break; }
        case '&':
            if (k == KI) e = ref(a) + " & " + ref(b);
            else if (kind(a) == KM && kind(b) == KM) e = "__riscv_vmand_mm_b32(" + ref(a) + ", " + ref(b) + ", 8)";
            else { int si = kind(a) == KI ? a : b, mi = kind(a) == KI ? b : a; e = "(" + ref(si) + " ? " + ref(mi) + " : __riscv_vmclr_m_b32(8))"; }
            break;
        case '+': case '-': case '*': case '/':
            if (k == KS) { e = ref(a) + " " + n.op + " " + ref(b); break; }
            if (fma_of[i] >= 0) {
                int m = fma_of[i], x = (m == a) ? b : a;
                nf++;
                if (n.op == '+') e = fmaop("vfmacc", x, m);
                else if (m == b) e = fmaop("vfnmsac", x, m);       /* x - m */
                else e = fmaop("vfmsac", x, m);                     /* m - x */
                break;
            }
            if (n.op == '/' && kind(a) == KV && kind(b) == KS) { e = "GDIVS(" + ref(a) + ", " + ref(b) + ")"; break; }   /* vector / scalar */
            e = vv(n.op == '+' ? "vfadd" : (n.op == '-' ? "vfsub" : (n.op == '*' ? "vfmul" : "vfdiv")), a, b);
            break;
        case 'n': e = k == KS ? "-" + ref(a) : "__riscv_vfneg_v_f32m1(" + ref(a) + ", 8)"; break;
        case 'q': e = k == KS ? "sqrtf(" + ref(a) + ")" : "__riscv_vfsqrt_v_f32m1(" + ref(a) + ", 8)"; break;
        case 'f': e = k == KS ? "floorf(" + ref(a) + ")" : "g_floor(" + ref(a) + ")"; break;
        // VMAX / VMIN / VABS as the C builds define them: VSEL(a > b, a, b), VSEL(a < b, a, b), VSEL(x < 0, -x, x)
        // with a constant bound c: VSEL(a > c, a, c) = vfmax(a, c) for c not NaN / -0 (fmax gives c for a NaN, and -0 < +0), and
        // VSEL(a < c, a, c) = vfmin(a, c) for c not NaN / +-0: the same bits, one instruction instead of a compare and a merge
        case 'M': if (k == KS) e = "(" + ref(a) + " > " + ref(b) + " ? " + ref(a) + " : " + ref(b) + ")";
                  else if (kind(a) == KV && g_nodes[b].op == 'k' && !std::signbit(g_nodes[b].v) && g_nodes[b].v == g_nodes[b].v)
                      e = "__riscv_vfmax_vf_f32m1(" + ref(a) + ", " + ref(b) + ", 8)";
                  else { Kind km; e = vsel(cmp('<', b, a, km), a, b); } break;
        case 'm': if (k == KS) e = "(" + ref(a) + " < " + ref(b) + " ? " + ref(a) + " : " + ref(b) + ")";
                  else if (kind(a) == KV && g_nodes[b].op == 'k' && g_nodes[b].v != 0 && g_nodes[b].v == g_nodes[b].v)
                      e = "__riscv_vfmin_vf_f32m1(" + ref(a) + ", " + ref(b) + ", 8)";
                  else { Kind km; e = vsel(cmp('<', a, b, km), a, b); } break;
        case 'a': e = k == KS ? "(" + ref(a) + " < 0.0f ? -" + ref(a) + " : " + ref(a) + ")"
                              : "__riscv_vmerge_vvm_f32m1(" + ref(a) + ", __riscv_vfneg_v_f32m1(" + ref(a) + ", 8), __riscv_vmflt_vf_f32m1_b32(" + ref(a) + ", 0.0f, 8), 8)"; break;
        case '?':
            if (kind(a) == KM) e = vsel(ref(a), b, n.c);
            else if (k == KS) e = "(" + ref(a) + " ? " + ref(b) + " : " + ref(n.c) + ")";
            else e = "(" + ref(a) + " ? " + vref(b) + " : " + vref(n.c) + ")";
            break;
        default: fprintf(stderr, "op %c\n", n.op); exit(1);
        }
        st.push_back("    " + std::string(k == KV ? "const V" : (k == KS ? "const float" : (k == KM ? "const vbool32_t" : "const int"))) + " t" + std::to_string(i) + " = " + e + ";");
        st_node.push_back(i);
        (k == KV ? nv : (k == KM ? nm : ns))++;
    }
    // outputs: stored right after their value (frees the register), but after the last read of an input of the same name
    auto mentions = [&](const std::string &t, const std::string &name) {
        for (size_t p = t.find(name); p != std::string::npos; p = t.find(name, p + 1))
            if (p == 0 || !(isalnum((unsigned char)t[p - 1]) || t[p - 1] == '_')) return true;
        return false;
    };
    std::vector<std::vector<std::string>> after(st.size() + 1);
    std::map<int, int> defpos;
    for (size_t k = 0; k < st_node.size(); k++) defpos[st_node[k]] = (int)k;
    for (auto &o : B.out) {
        int dn = g_nodes[o.second].op == 'e' || g_nodes[o.second].op == 'E' ? g_nodes[o.second].a : o.second;   /* hmap / sincos element */
        int pos = defpos.count(dn) ? defpos[dn] : -1;
        for (size_t k = 0; k < st.size(); k++) if (mentions(st[k], o.first)) pos = std::max(pos, (int)k);
        after[pos + 1].push_back("    " + o.first + " = " + vref(o.second) + ";");
    }
    std::ostringstream s;
    s << "static inline __attribute__((always_inline)) " << B.sig << "\n{\n";
    for (auto &x : after[0]) s << x << "\n";
    for (size_t k = 0; k < st.size(); k++) { s << st[k] << "\n"; for (auto &x : after[k + 1]) s << x << "\n"; }
    s << "}\n";
    printf("/* %d vector ops (%d fused multiply-adds), %d mask ops, %d scalar ops */\n%s\n", nv, nf, nm, ns, s.str().c_str());
}

static std::string nm(const char *p, int i) { return std::string(p) + "[" + std::to_string(i) + "]"; }
static void base_in(Base &B)    /* Base as a flat V array: p 0-2, q 3-6, v 7-9, w 10-12 */
{
    for (int i = 0; i < 3; i++) { B.p[i] = tin(nm("B", i)); B.v[i] = tin(nm("B", 7 + i)); B.w[i] = tin(nm("B", 10 + i)); }
    for (int i = 0; i < 4; i++) B.q[i] = tin(nm("B", 3 + i));
}
static void base_out(Block &b, const Base &B)
{
    for (int i = 0; i < 3; i++) { b.out.push_back({nm("B", i), B.p[i].id}); b.out.push_back({nm("B", 7 + i), B.v[i].id}); b.out.push_back({nm("B", 10 + i), B.w[i].id}); }
    for (int i = 0; i < 4; i++) b.out.push_back({nm("B", 3 + i), B.q[i].id});
}
static void wout(Block &b, const LegW &W, const char *w)     /* LegW as a flat V array: c 0-2, s 3-5, Dinv 6-8, u 9-11, U 12-29, cb 30-47 */
{
    for (int k = 0; k < 3; k++) {
        b.out.push_back({nm(w, k), W.c[k].id}); b.out.push_back({nm(w, 3 + k), W.s[k].id});
        b.out.push_back({nm(w, 6 + k), W.Dinv[k].id}); b.out.push_back({nm(w, 9 + k), W.u[k].id});
        for (int i = 0; i < 6; i++) { b.out.push_back({nm(w, 12 + 6 * k + i), W.U[k][i].id}); b.out.push_back({nm(w, 30 + 6 * k + i), W.cb[k][i].id}); }
    }
}
static void win(LegW &W, int L)
{
    char w[16]; snprintf(w, sizeof w, "W%d", L);
    for (int k = 0; k < 3; k++) {
        W.c[k] = tin(nm(w, k)); W.s[k] = tin(nm(w, 3 + k)); W.Dinv[k] = tin(nm(w, 6 + k)); W.u[k] = tin(nm(w, 9 + k));
        for (int i = 0; i < 6; i++) { W.U[k][i] = tin(nm(w, 12 + 6 * k + i)); W.cb[k][i] = tin(nm(w, 30 + 6 * k + i)); }
    }
}
static int begin() { g_hash.clear(); return (int)g_nodes.size(); }

int main(int argc, char **argv)
{
    if (argc > 1) g_order = atoi(argv[1]);
    if (argc > 2) g_cap = atoi(argv[2]);
    g_scalar_in = {"SX", "SY", "DTS", "TT"};
    printf("/* gmpc_genrvv.h: generated by tools/gen/trace_rvv.cc (order %d) from gmpc_model.h; do not edit.\n"
           " * k1-opt2 CPU rollout blocks for the GMPC_RVVF build (gmpc_cpu.c, GMPC_GENRVV). */\n", g_order);
    printf("#define GV(x) VS(x)\n"
           "#ifdef GMPC_GEN_RCP   /* opt-in: vector / scalar as a product with the scalar's reciprocal (<= 1 ulp from the quotient) */\n"
           "#define GDIVS(v, s) __riscv_vfmul_vf_f32m1((v), 1.0f / (s), 8)\n#else\n#define GDIVS(v, s) __riscv_vfdiv_vf_f32m1((v), (s), 8)\n#endif\n"
           "/* floorf on RVV: truncation, minus 1 where x < trunc(x), x's sign (floor(-0) = -0, (-1, 0) -> -1); |x| >= 2^23, inf, NaN: x */\n"
           "static inline __attribute__((always_inline)) V g_floor(V x)\n{\n"
           "    V t = __riscv_vfcvt_f_x_v_f32m1(__riscv_vfcvt_rtz_x_f_v_i32m1(x, 8), 8);\n"
           "    V f = __riscv_vfsgnj_vv_f32m1(__riscv_vfsub_vf_f32m1_mu(__riscv_vmflt_vv_f32m1_b32(x, t, 8), t, t, 1.0f, 8), x, 8);\n"
           "    return __riscv_vmerge_vvm_f32m1(x, f, __riscv_vmflt_vf_f32m1_b32(__riscv_vfabs_v_f32m1(x, 8), 8388608.0f, 8), 8);\n}\n"
           "/* sincos_v (gmpc_model.h) with the quadrant as an integer: m = k & 3, odd = k & 1 of k = floor(2x / pi + 1/2) (the model's\n"
           " * j - 4 floor(j / 4) and m - 2 floor(m / 2) for |k| < 2^31), the signs by flipping the sign bit (= the model's +-1 products) */\n"
           "static inline __attribute__((always_inline)) void g_sincos(V x, V *s, V *c)\n{\n"
           "    V j = g_floor(x * VS(0.63661977236758134) + VS(0.5));\n"
           "    V y = (x - j * VS(1.5707963267341256)) - j * VS(6.0771005065061922e-11);\n"
           "    V y2 = y * y;\n"
           "    V sp = y + y * y2 * (VS(-1.6666666666666666e-1) + y2 * (VS(8.3333333333333332e-3) + y2 * (VS(-1.9841269841269841e-4) + y2 * VS(2.7557319223985893e-6))));\n"
           "    V cp = VS(1) + y2 * (VS(-0.5) + y2 * (VS(4.1666666666666664e-2) + y2 * (VS(-1.3888888888888889e-3) + y2 * (VS(2.4801587301587302e-5) - y2 * VS(2.7557319223985888e-7)))));\n"
           "    vint32m1_t k = __riscv_vfcvt_rtz_x_f_v_i32m1(j, 8);\n"
           "    vbool32_t odd = __riscv_vmsne_vx_i32m1_b32(__riscv_vand_vx_i32m1(k, 1, 8), 0, 8);\n"
           "    vint32m1_t ss = __riscv_vsll_vx_i32m1(__riscv_vand_vx_i32m1(k, 2, 8), 30, 8);\n"
           "    vint32m1_t cc = __riscv_vsll_vx_i32m1(__riscv_vxor_vv_i32m1(k, __riscv_vsra_vx_i32m1(k, 1, 8), 8), 31, 8);\n"
           "    V a = __riscv_vmerge_vvm_f32m1(sp, cp, odd, 8), b = __riscv_vmerge_vvm_f32m1(cp, sp, odd, 8);\n"
           "    *s = __riscv_vreinterpret_v_i32m1_f32m1(__riscv_vxor_vv_i32m1(__riscv_vreinterpret_v_f32m1_i32m1(a), ss, 8));\n"
           "    *c = __riscv_vreinterpret_v_i32m1_f32m1(__riscv_vxor_vv_i32m1(__riscv_vreinterpret_v_f32m1_i32m1(b), cc, 8));\n}\n\n");
    /* ---- gen_pre: frame + trunk */
    {
        int first = begin();
        Base B; base_in(B);
        V R[9], v0[6], IA[21], pA[6];
        fo_base_frame(&B, R, v0);
        fo_trunk_init(v0, IA, pA);
        Block b{"void gen_pre(const V *__restrict B, V *__restrict R, V *__restrict v0, V *__restrict IA, V *__restrict pA)", {}, ""};
        for (int i = 0; i < 9; i++) b.out.push_back({nm("R", i), R[i].id});
        for (int i = 0; i < 6; i++) b.out.push_back({nm("v0", i), v0[i].id});
        for (int i = 0; i < 21; i++) b.out.push_back({nm("IA", i), IA[i].id});
        for (int i = 0; i < 6; i++) b.out.push_back({nm("pA", i), pA[i].id});
        emit(b, first);
    }
    /* ---- gen_p1: one leg, phase 1 */
    {
        int first = begin();
        V R[9], pb[3], v0[6], q[3], qd[3], tg[3], IAo[21], pAo[6];
        for (int i = 0; i < 9; i++) R[i] = tin(nm("R", i));
        for (int i = 0; i < 6; i++) v0[i] = tin(nm("v0", i));
        for (int i = 0; i < 3; i++) { pb[i] = tin(nm("B", i)); q[i] = tin(nm("q", i)); qd[i] = tin(nm("qd", i)); tg[i] = tin(nm("tg", i)); }
        LegW W;
        fo_leg_phase1(-1, nullptr, 0, R, pb, v0, q, qd, tg, tin("DTS"), &W, IAo, pAo);
        Block b{"void gen_p1(const float *__restrict P, const float *mapa, float SX, float SY, float DTS, const V *__restrict R, "
                "const V *__restrict B, const V *__restrict v0, const V *__restrict q, const V *__restrict qd, const V *__restrict tg, "
                "V *__restrict W, V *__restrict IA, V *__restrict pA)", {}, ""};
        wout(b, W, "W");
        for (int i = 0; i < 21; i++) b.out.push_back({nm("IA", i), (tin(nm("IA", i)) + IAo[i]).id});
        for (int i = 0; i < 6; i++) b.out.push_back({nm("pA", i), (tin(nm("pA", i)) + pAo[i]).id});
        emit(b, first);
    }
    /* ---- gen_post: trunk solve, phase 2 of the four legs, integration */
    {
        int first = begin();
        Base B; base_in(B);
        V R[9], v0[6], IA[21], pA[6], a0[6], q[12], qd[12], qdd[12];
        for (int i = 0; i < 9; i++) R[i] = tin(nm("R", i));
        for (int i = 0; i < 6; i++) v0[i] = tin(nm("v0", i));
        for (int i = 0; i < 21; i++) IA[i] = tin(nm("IA", i));
        for (int i = 0; i < 6; i++) pA[i] = tin(nm("pA", i));
        for (int i = 0; i < 12; i++) { q[i] = tin(nm("q", i)); qd[i] = tin(nm("qd", i)); }
        V dts = tin("DTS");
        fo_trunk_solve(IA, pA, a0);
        for (int L = 0; L < 4; L++) { LegW W; win(W, L); fo_leg_phase2(L, &W, a0, qdd + 3 * L); }
        fo_base_integrate(&B, R, v0 + 3, a0, dts);
        Block b{"void gen_post(float DTS, V *__restrict B, const V *__restrict R, const V *__restrict v0, const V *__restrict IA, "
                "const V *__restrict pA, const V *__restrict W0, const V *__restrict W1, const V *__restrict W2, const V *__restrict W3, "
                "V *__restrict q, V *__restrict qd)", {}, ""};
        base_out(b, B);
        for (int i = 0; i < 12; i++) {
            V nqd = qd[i] + dts * qdd[i];
            V nq = q[i] + dts * nqd;
            b.out.push_back({nm("qd", i), nqd.id}); b.out.push_back({nm("q", i), nq.id});
        }
        emit(b, first);
    }
    /* ---- gen_rw1: round-1 reward of one tick (base + legs 0..3) */
    {
        int first = begin();
        Base B; base_in(B);
        V q[12];
        for (int i = 0; i < 12; i++) q[i] = tin(nm("q", i));
        V r = fo_reward_v1(nullptr, 0, 1, &B, q, tin("TT"));
        Block b{"void gen_rw1(const float *__restrict P, const float *mapa, const float *mapb, float TT, const V *__restrict B, "
                "const V *__restrict q, V *__restrict r)", {{"r[0]", r.id}}, ""};
        emit(b, first);
    }
    /* ---- gen_rw0: round-0 reward of one tick (fo_group's else branch: legs then base) */
    {
        int first = begin();
        Base B; base_in(B);
        V q[12], R[9];
        for (int i = 0; i < 12; i++) q[i] = tin(nm("q", i));
        quat2mat(B.q, R);
        V rb = fo_reward_base(nullptr, 1, &B), rl = VS(0);
        for (int L = 0; L < 4; L++) {
            V foot[3];
            fo_foot_world(L, R, B.p, q + 3 * L, foot);
            rl += fo_reward_leg(L, nullptr, 0, foot, tin("TT"));
        }
        V r = rl + rb;
        Block b{"void gen_rw0(const float *__restrict P, const float *mapa, const float *mapb, float TT, const V *__restrict B, "
                "const V *__restrict q, V *__restrict r)", {{"r[0]", r.id}}, ""};
        emit(b, first);
    }
    return 0;
}
