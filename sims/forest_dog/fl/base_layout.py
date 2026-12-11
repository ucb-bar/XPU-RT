"""forest_ground_lang_v1 base layout: fpr.layout.make_layout (forest_photoreal, read-only source) with the fork
(spur) forced on every trail and made a real branch. The source is read, patched with asserted replacements (each
must match exactly once) and executed as this module's namespace, so the generator is otherwise verbatim:

  * fork: the source's draw `rng.random() < 0.3` is still consumed, then fork = True on every trail;
  * spur: junction s_j ~ U(max(14, 0.35 L), L - 22) m, length U(18, 26) m, curvature cap 0.06 1/m, width
    w(s_j) x U(0.85, 1.0), heading offset side x U(30, 50) deg (source: s_j U(12, L-15), length U(6, 15), kappa 0.08,
    width x U(0.6, 0.9), 25-60 deg);
  * divergence: a spur draw is accepted only if every spur point >= 6 m from the junction (arc) lies >= w/2 + w_sp/2
    + 3.0 m from the main-trail polyline; up to 90 draws (fresh random numbers; draws 31-90 with a 14-18 m spur,
    draws 61-90 with offsets up to 60 deg), else the trail seed raises.
Everything after the spur (terrain, trees, shrubs, undergrowth, groundcover, litter, logs, stumps, roots, rocks) is the
source code; it places objects around the main trail and the spur (source trail_dist).
"""
import hashlib, os

SRC = os.path.join(os.environ.get("FPR_CODE", os.path.join(os.environ.get("RISKYBIRD_SIM", ""), "riskybird_sim", "forest")), "fpr", "layout.py")
_s = open(SRC).read()
SRC_MD5 = hashlib.md5(_s.encode()).hexdigest()


def _sub(old, new):
    global _s
    n = _s.count(old)
    assert n == 1, (n, old[:120])
    _s = _s.replace(old, new)


_sub('fork=bool(rng.random() < 0.3),', 'fork=bool(rng.random() < 0.3) or True,')
_sub('''        s0 = float(rng.uniform(12, max(13, P["length"] - 15)))
        x, y, z, w, h = tr.at(s0)
        side = 1 if rng.random() < 0.5 else -1
        sp, _ = make_trail(rng, float(rng.uniform(6, 15)), 0.08, w * float(rng.uniform(0.6, 0.9)), 0.1, 0.0, 20.0,
                           start=(float(x), float(y)), heading0=float(h + side * math.radians(rng.uniform(25, 60))))
        sp.z = sp.z + z
        spur = sp''',
'''        for _try in range(90):
            s0 = float(rng.uniform(max(14.0, 0.35 * P["length"]), P["length"] - 22.0))
            x, y, z, w, h = tr.at(s0)
            side = 1 if rng.random() < 0.5 else -1
            wsp = w * float(rng.uniform(0.85, 1.0))
            lsp = float(rng.uniform(18, 26)) if _try < 30 else float(rng.uniform(14, 18))
            amax = 50 if _try < 60 else 60
            sp, _ = make_trail(rng, lsp, 0.06, wsp, 0.1, 0.0, 20.0,
                               start=(float(x), float(y)), heading0=float(h + side * math.radians(rng.uniform(30, amax))))
            sp.z = sp.z + z
            far = sp.s >= 6.0
            dmain, _, _ = polyline_dist(sp.xy[far, 0], sp.xy[far, 1], tr.xy)
            if (dmain >= w / 2 + wsp / 2 + 3.0).all():
                break
        else:
            raise RuntimeError(f"seed {seed}: no diverging spur")
        spur = sp
        P["fork_s"] = round(s0, 3); P["fork_side"] = side''')
if "from .paths import catalog_path" in _s:      # XPU-RT port: riskybird-sim's fpr/layout.py imports its catalog path relatively
    _sub("from .paths import catalog_path", "from fpr.paths import catalog_path")
_ns = {"__name__": "fl._fpr_layout_lang", "__file__": SRC}
exec(compile(_s, SRC + " [forest_lang patched]", "exec"), _ns)
make_layout = _ns["make_layout"]
LayoutGeom = _ns["LayoutGeom"]
load_catalog = _ns["load_catalog"]
polyline_dist = _ns["polyline_dist"]
PATCHED_MD5 = hashlib.md5(_s.encode()).hexdigest()
