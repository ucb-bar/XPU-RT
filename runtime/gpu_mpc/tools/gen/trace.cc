// trace.cc: emit the gmpc model as straight-line OpenCL blocks (src/gmpc_gen.h) by tracing gmpc_model.h with a symbolic
// scalar (trace_sym.hpp). Blocks (macros; inputs / outputs are the kernel's scalar variables, see gmpc.cl):
//   GEN_FO_P1   one leg (lane), phase 1: base frame, outward velocities, foot contact, inward articulated inertia;
//               writes the lane's trunk contribution to xch[XB + 0..26] and keeps the leg's ABA terms in w* variables
//   GEN_FO_P2   after the exchange: trunk inertia + the four contributions (IS*, PS*), 6x6 solve, joint accelerations,
//               semi-implicit Euler of the base and the lane's joints
//   GEN_FO_RW   reward of the tick: RL (the lane's foot terms) and RB (the base terms, given HSUM: the 4 hips' filled heights)
//   GEN_FO_HIP  HIP: the filled-map height under the lane's hip
//   GEN_SRBD    one SRBD tick: clip, step, reward RS
// Build: g++ -O1 -std=c++17 -DGMPC_TRACE -I src -I tools/gen tools/gen/trace.cc -o build/trace && build/trace > src/gmpc_gen.h
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <sstream>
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

int tmk(char op, int a, int b, int c, double v, const std::string &s)
{
    double x, y;
    bool ca = isc(a, &x), cb = isc(b, &y);
    switch (op) {                     // folding and simplification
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

static const char *g_mapname[2] = {"mapa", "mapb"};
H4 hmap(MAPT m, CP float *P, V x, V y)
{
    (void)P;
    int h = tmk('H', x.id, y.id, m);
    H4 r;
    r.x = Sym::of(tmk('e', h, -1, -1, 0)); r.y = Sym::of(tmk('e', h, -1, -1, 1));
    r.z = Sym::of(tmk('e', h, -1, -1, 2)); r.w = Sym::of(tmk('e', h, -1, -1, 3));
    return r;
}

// ---- emitter
static bool g_vec2 = false;      // emit the block for two samples per work-item (float2; scalars broadcast)
static bool g_half = false;      // emit the block in half precision (inputs / map reads / constants converted)
static std::string ref(int i)
{
    const TNode &n = g_nodes[i];
    char b[96];
    if (n.op == 'k') { snprintf(b, sizeof b, g_vec2 ? "((float2)(%.9ef))" : (g_half ? "((half)%.6ef)" : "%.9ef"), n.v); return b; }
    if (n.op == 'i') return g_vec2 ? "((float2)(" + n.s + "))" : (g_half ? "((half)(" + n.s + "))" : n.s);
    if (n.op == 'e') { static const char *c = "xyzw"; snprintf(b, sizeof b, g_half ? "((half)h%d.%c)" : "h%d.%c", n.a, c[(int)n.v]); return b; }
    snprintf(b, sizeof b, "t%d", i);
    return b;
}
static void mark(int i, std::vector<char> &u) { if (i < 0 || u[i]) return; u[i] = 1; mark(g_nodes[i].a, u); mark(g_nodes[i].b, u); if (g_nodes[i].op == '?') mark(g_nodes[i].c, u); }

struct Block { std::string name; std::vector<std::pair<std::string, int>> out; };
static int g_order = 0;          // emission order: 0 trace (creation), 1 ASAP (by dependency depth), 2 ALAP (by height to the outputs)
static void emit1(const Block &B, int first);
static void emit(const Block &B, int first)
{
    emit1(B, first);
    if (B.name.rfind("GEN_FO", 0) == 0 || B.name == "GEN_SRBD") {
        Block H = B; H.name += "_H"; g_half = true; emit1(H, first); g_half = false;
    }
    if (B.name.rfind("GEN_FO", 0) == 0) {     // two samples per work-item (float2): _V2
        Block V2 = B; V2.name += "_V2"; g_vec2 = true; emit1(V2, first); g_vec2 = false;
    }
    if (B.name.rfind("GEN_FO", 0) == 0) {     // order variants (same arithmetic): _D ASAP, _L ALAP
        Block D = B; D.name += "_D"; g_order = 1; emit1(D, first);
        Block A = B; A.name += "_L"; g_order = 2; emit1(A, first);
        Block Rm = B; Rm.name += "_R"; g_order = 3; emit1(Rm, first); g_order = 0;
    }
}
static void emit1(const Block &B, int first)
{
    std::vector<char> used(g_nodes.size(), 0);
    for (auto &o : B.out) mark(o.second, used);
    std::ostringstream s;
    int nops = 0;
    s << "#define " << B.name << " \\\n{ \\\n";
    // emission order
    std::vector<int> ord, dpt(g_nodes.size(), 0), hgt(g_nodes.size(), 0);
    for (size_t i = first; i < g_nodes.size(); i++) {
        if (!used[i]) continue;
        const TNode &n = g_nodes[i];
        for (int a : {n.a, n.b, n.op == '?' ? n.c : -1}) if (a >= first) dpt[i] = std::max(dpt[i], dpt[a] + 1);
        ord.push_back((int)i);
    }
    for (int k = (int)ord.size() - 1; k >= 0; k--) {        // height: longest path to a block output
        const TNode &n = g_nodes[ord[k]];
        for (int a : {n.a, n.b, n.op == '?' ? n.c : -1}) if (a >= first && used[a]) hgt[a] = std::max(hgt[a], hgt[ord[k]] + 1);
    }
    int maxh = 0;
    for (int i : ord) maxh = std::max(maxh, hgt[i]);
    if (g_order == 3) {          // greedy register-minimising list schedule: prefer ready nodes that end operand lifetimes
        std::map<int, int> pos; for (size_t k = 0; k < ord.size(); k++) pos[ord[k]] = (int)k;
        std::vector<std::vector<int>> users(g_nodes.size());
        std::vector<int> nops_(g_nodes.size(), 0), remain(g_nodes.size(), 0);
        auto opnds = [&](int i) { const TNode &n = g_nodes[i]; std::vector<int> v;
            for (int a : {n.a, n.b, n.op == '?' ? n.c : -1}) if (a >= first && used[a] && g_nodes[a].op != 'k' && g_nodes[a].op != 'i') v.push_back(a);
            std::sort(v.begin(), v.end()); v.erase(std::unique(v.begin(), v.end()), v.end()); return v; };
        for (int i : ord) for (int a : opnds(i)) { users[a].push_back(i); nops_[i]++; }
        for (int i : ord) remain[i] = (int)users[i].size();
        std::vector<char> done(g_nodes.size(), 0);
        std::vector<int> ready, out_;
        for (int i : ord) if (nops_[i] == 0) ready.push_back(i);
        while (!ready.empty()) {
            int best = -1, bs = -1000000;
            for (size_t r = 0; r < ready.size(); r++) {
                int i = ready[r], sc = 0;
                for (int a : opnds(i)) if (remain[a] == 1) sc++;
                sc = sc * 4096 - pos[i] / 1;          // tie: trace order
                if (sc > bs) { bs = sc; best = (int)r; }
            }
            int i = ready[best]; ready.erase(ready.begin() + best); out_.push_back(i); done[i] = 1;
            for (int a : opnds(i)) remain[a]--;
            for (int u : users[i]) if (--nops_[u] == 0) ready.push_back(u);
        }
        ord = out_;
    }
    if (g_order == 1) std::stable_sort(ord.begin(), ord.end(), [&](int x, int y) { return dpt[x] < dpt[y]; });
    if (g_order == 2) std::stable_sort(ord.begin(), ord.end(), [&](int x, int y) { return maxh - hgt[x] < maxh - hgt[y]; });
    for (int i : ord) {
        const TNode &n = g_nodes[i];
        std::string a = n.a >= 0 ? ref(n.a) : "", b = n.b >= 0 ? ref(n.b) : "";
        switch (n.op) {
        case 'k': case 'i': case 'e': continue;
        case 'H': s << (g_vec2 ? "    H4V2 h" : "    H4 h") << i << (g_vec2 ? " = hmap2(" : " = hmap(") << g_mapname[n.c] << ", P, " << a << ", " << b << "); \\\n"; continue;
        case '<': s << (g_vec2 ? "    const int2 t" : "    const int t") << i << " = " << a << " < " << b << "; \\\n"; continue;
        case 'l': s << (g_vec2 ? "    const int2 t" : "    const int t") << i << " = " << a << " <= " << b << "; \\\n"; continue;
        case '&': s << (g_vec2 ? "    const int2 t" : "    const int t") << i << " = " << a << " & " << b << "; \\\n"; continue;
        }
        s << (g_vec2 ? "    const float2 t" : (g_half ? "    const half t" : "    const float t")) << i << " = ";
        switch (n.op) {
        case '+': s << a << " + " << b; break;
        case '-': s << a << " - " << b; break;
        case '*': s << a << " * " << b; break;
        case '/': s << a << " / " << b; break;
        case 'n': s << "-" << a; break;
        case 'q': s << "sqrt(" << a << ")"; break;
        case 'M': s << "fmax(" << a << ", " << b << ")"; break;
        case 'm': s << "fmin(" << a << ", " << b << ")"; break;
        case 'f': s << "floor(" << a << ")"; break;
        case 'a': s << "fabs(" << a << ")"; break;
        case '?': if (g_vec2) s << "select(" << ref(n.c) << ", " << b << ", " << a << ")"; else s << "(" << a << " ? " << b << " : " << ref(n.c) << ")"; break;
        default: fprintf(stderr, "op %c\n", n.op); exit(1);
        }
        s << "; \\\n";
        nops++;
    }
    for (size_t k = 0; k < B.out.size(); k++) s << (g_vec2 ? "    const float2 o" : "    const float o") << k << (g_vec2 ? " = " : " = (float)") << ref(B.out[k].second) << "; \\\n";
    for (size_t k = 0; k < B.out.size(); k++) s << "    " << B.out[k].first << " = o" << k << "; \\\n";
    s << "}\n";
    // critical path (longest dependency chain, every operation 1; map reads count 1) and ILP = operations / path
    std::vector<int> dep(g_nodes.size(), 0);
    int path = 0;
    for (size_t i = first; i < g_nodes.size(); i++) {
        if (!used[i]) continue;
        const TNode &n = g_nodes[i];
        if (n.op == 'k' || n.op == 'i') continue;
        int d = 0;
        for (int a : {n.a, n.b, n.op == '?' ? n.c : -1}) if (a >= first && a >= 0) d = std::max(d, dep[a]);
        dep[i] = d + (n.op == 'e' ? 0 : 1);
        path = std::max(path, dep[i]);
    }
    printf("/* %s: %d operations, critical path %d, ILP %.1f */\n%s\n", B.name.c_str(), nops, path, path ? (double)nops / path : 0.0, s.str().c_str());
}

static std::string nm(const char *p, int i) { return std::string(p) + std::to_string(i); }
static std::string nm2(const char *p, int i, int j) { return std::string(p) + std::to_string(i) + "_" + std::to_string(j); }

static void base_in(Base &B)
{
    for (int i = 0; i < 3; i++) { B.p[i] = tin(nm("bp", i)); B.v[i] = tin(nm("bv", i)); B.w[i] = tin(nm("bw", i)); }
    for (int i = 0; i < 4; i++) B.q[i] = tin(nm("bq", i));
}
static void base_out(Block &b, const Base &B)
{
    for (int i = 0; i < 3; i++) { b.out.push_back({nm("bp", i), B.p[i].id}); b.out.push_back({nm("bv", i), B.v[i].id}); b.out.push_back({nm("bw", i), B.w[i].id}); }
    for (int i = 0; i < 4; i++) b.out.push_back({nm("bq", i), B.q[i].id});
}

int main()
{
    printf("/* gmpc_gen.h: generated by tools/gen/trace.cc from gmpc_model.h; do not edit */\n");
    /* ---- phase 1 */
    {
        int first = (int)g_nodes.size(); g_hash.clear();
        Base B; base_in(B);
        V q[3], qd[3], tg[3], R[9], v0[6], IAo[21], pAo[6];
        for (int i = 0; i < 3; i++) { q[i] = tin(nm("q", i)); qd[i] = tin(nm("qd", i)); tg[i] = tin(nm("tg", i)); }
        LegW W;
        fo_base_frame(&B, R, v0);
        fo_leg_phase1(-1, nullptr, 0, R, B.p, v0, q, qd, tg, tin("DTS"), &W, IAo, pAo);
        Block b{"GEN_FO_P1", {}};
        for (int k = 0; k < 3; k++) {
            b.out.push_back({nm("wc", k), W.c[k].id}); b.out.push_back({nm("ws", k), W.s[k].id});
            b.out.push_back({nm("wDi", k), W.Dinv[k].id}); b.out.push_back({nm("wu", k), W.u[k].id});
            for (int i = 0; i < 6; i++) { b.out.push_back({nm2("wU", k, i), W.U[k][i].id}); b.out.push_back({nm2("wcb", k, i), W.cb[k][i].id}); }
        }
        for (int i = 0; i < 21; i++) b.out.push_back({"xch[XB + " + std::to_string(i) + "]", IAo[i].id});
        for (int i = 0; i < 6; i++) b.out.push_back({"xch[XB + " + std::to_string(21 + i) + "]", pAo[i].id});
        emit(b, first);
    }
    /* ---- phase 2 */
    {
        int first = (int)g_nodes.size(); g_hash.clear();
        Base B; base_in(B);
        V q[3], qd[3], R[9], v0[6], IA[21], pA[6], a0[6], qdd[3];
        for (int i = 0; i < 3; i++) { q[i] = tin(nm("q", i)); qd[i] = tin(nm("qd", i)); }
        LegW W;
        for (int k = 0; k < 3; k++) {
            W.c[k] = tin(nm("wc", k)); W.s[k] = tin(nm("ws", k)); W.Dinv[k] = tin(nm("wDi", k)); W.u[k] = tin(nm("wu", k));
            for (int i = 0; i < 6; i++) { W.U[k][i] = tin(nm2("wU", k, i)); W.cb[k][i] = tin(nm2("wcb", k, i)); }
        }
        V dts = tin("DTS");
        fo_base_frame(&B, R, v0);
        fo_trunk_init(v0, IA, pA);
        for (int i = 0; i < 21; i++) IA[i] += tin(nm("IS", i));
        for (int i = 0; i < 6; i++) pA[i] += tin(nm("PS", i));
        fo_trunk_solve(IA, pA, a0);
        fo_leg_phase2(-1, &W, a0, qdd);
        fo_base_integrate(&B, R, v0 + 3, a0, dts);
        Block b{"GEN_FO_P2", {}};
        base_out(b, B);
        for (int i = 0; i < 3; i++) {
            V nqd = qd[i] + dts * qdd[i];
            V nq = q[i] + dts * nqd;
            b.out.push_back({nm("qd", i), nqd.id}); b.out.push_back({nm("q", i), nq.id});
        }
        emit(b, first);
    }
    /* ---- phase 2, register-lean variant: joint cos / sin recomputed from q (not carried across the exchange) */
    {
        int first = (int)g_nodes.size(); g_hash.clear();
        Base B; base_in(B);
        V q[3], qd[3], R[9], v0[6], IA[21], pA[6], a0[6], qdd[3];
        for (int i = 0; i < 3; i++) { q[i] = tin(nm("q", i)); qd[i] = tin(nm("qd", i)); }
        LegW W;
        for (int k = 0; k < 3; k++) {
            sincos_v(q[k], &W.s[k], &W.c[k]); W.Dinv[k] = tin(nm("wDi", k)); W.u[k] = tin(nm("wu", k));
            for (int i = 0; i < 6; i++) { W.U[k][i] = tin(nm2("wU", k, i)); W.cb[k][i] = tin(nm2("wcb", k, i)); }
        }
        V dts = tin("DTS");
        fo_base_frame(&B, R, v0);
        fo_trunk_init(v0, IA, pA);
        for (int i = 0; i < 21; i++) IA[i] += tin(nm("IS", i));
        for (int i = 0; i < 6; i++) pA[i] += tin(nm("PS", i));
        fo_trunk_solve(IA, pA, a0);
        fo_leg_phase2(-1, &W, a0, qdd);
        fo_base_integrate(&B, R, v0 + 3, a0, dts);
        Block b{"GEN_FO_P2R", {}};
        base_out(b, B);
        for (int i = 0; i < 3; i++) {
            V nqd = qd[i] + dts * qdd[i];
            V nq = q[i] + dts * nqd;
            b.out.push_back({nm("qd", i), nqd.id}); b.out.push_back({nm("q", i), nq.id});
        }
        emit(b, first);
    }
    /* ---- reward */
    {
        int first = (int)g_nodes.size(); g_hash.clear();
        Base B; base_in(B);
        V q[3], R[9], foot[3];
        for (int i = 0; i < 3; i++) q[i] = tin(nm("q", i));
        quat2mat(B.q, R);
        fo_foot_world(-1, R, B.p, q, foot);
        V rl = fo_reward_leg(-1, nullptr, 0, foot, tin("TT"));
        V rb = fo_reward_base_h(nullptr, &B, tin("HSUM"));
        Block b{"GEN_FO_RW", {{"RL", rl.id}, {"RB", rb.id}}};
        emit(b, first);
    }
    /* ---- round-1 reward (GP_COSTV1): the lane's leg terms RL and the base terms RB */
    {
        int first = (int)g_nodes.size(); g_hash.clear();
        Base B; base_in(B);
        V q[3];
        for (int i = 0; i < 3; i++) q[i] = tin(nm("q", i));
        V rl = fo_reward_v1_leg(-1, nullptr, 0, 1, &B, q, tin("TT"));
        V rb = fo_reward_v1_base(nullptr, 0, &B);
        Block b{"GEN_FO_RW1", {{"RL", rl.id}, {"RB", rb.id}}};
        emit(b, first);
    }
    /* ---- the lane's hip lookup (filled map) */
    {
        int first = (int)g_nodes.size(); g_hash.clear();
        Base B; base_in(B);
        V h = fo_hip_filled(-1, nullptr, 1, &B);
        Block b{"GEN_FO_HIP", {{"HIP", h.id}}};
        emit(b, first);
    }
    /* ---- SRBD tick */
    {
        int first = (int)g_nodes.size(); g_hash.clear();
        Srb S;
        for (int i = 0; i < 3; i++) { S.p[i] = tin(nm("sp", i)); S.v[i] = tin(nm("sv", i)); S.w[i] = tin(nm("sw", i)); }
        for (int i = 0; i < 4; i++) S.q[i] = tin(nm("sq", i));
        V f[12], pf[12];
        for (int i = 0; i < 12; i++) { f[i] = tin(nm("f", i)); pf[i] = tin(nm("pf", i)); }
        for (int i = 0; i < 4; i++) srbd_clip(nullptr, f + 3 * i, tin(nm("cn", i)));
        srbd_step(nullptr, &S, f, pf, tin("DT"));
        V r = srbd_reward(nullptr, &S, f);
        Block b{"GEN_SRBD", {}};
        for (int i = 0; i < 3; i++) { b.out.push_back({nm("sp", i), S.p[i].id}); b.out.push_back({nm("sv", i), S.v[i].id}); b.out.push_back({nm("sw", i), S.w[i].id}); }
        for (int i = 0; i < 4; i++) b.out.push_back({nm("sq", i), S.q[i].id});
        b.out.push_back({"RS", r.id});
        emit(b, first);
    }
    return 0;
}
