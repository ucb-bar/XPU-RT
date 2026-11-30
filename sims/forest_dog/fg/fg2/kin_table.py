"""D(ii) table: kinematic reference on forest_ground_v2 held-out trails, per (nav, V, people): success with 95 %
trail-cluster bootstrap CI (B = 10000), outcome counts, failure detail, mean progress.
python -m fg2.kin_table <runs/kin dir> > results/kin_v2.md"""
import collections, glob, json, os, sys
import numpy as np


def boot(rows, B=10000, seed=0):
    by = collections.defaultdict(list)
    for r in rows:
        by[r["trail_seed"]].append(float(r["success"]))
    T = list(by)
    rng = np.random.default_rng(seed)
    m = []
    for _ in range(B):
        pick = rng.integers(0, len(T), len(T))
        v = [x for j in pick for x in by[T[j]]]
        m.append(np.mean(v))
    return np.percentile(m, 2.5), np.percentile(m, 97.5)


def main(d):
    print("| nav | V (m/s) | people | n | success [95 % CI] | person | obstacle | off-trail | timeout | mean progress | failures (trail:rep outcome detail) |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    for sub in sorted(os.listdir(d)):
        rows = [json.loads(l) for f in sorted(glob.glob(os.path.join(d, sub, "*.jsonl"))) for l in open(f)]
        if not rows:
            continue
        nav, v, p = sub.split("_")
        c = collections.Counter(r["outcome"] for r in rows)
        lo, hi = boot(rows)
        fails = [f"{r['trail_seed']}:{r['rep']} {r['outcome']} {r.get('hit_kind') or ''}".strip() for r in rows if not r["success"]]
        n = len(rows)
        print(f"| {nav} | {v[1:]} | {p[1:]} | {n} | {c['success'] / n:.3f} [{lo:.2f}, {hi:.2f}] | {c['person']} | {c['obstacle']} | "
              f"{c['off_trail']} | {c['timeout']} | {np.mean([r['progress'] for r in rows]):.3f} | {'; '.join(fails[:30])}{' ...' if len(fails) > 30 else ''} |")


if __name__ == "__main__":
    main(sys.argv[1])
