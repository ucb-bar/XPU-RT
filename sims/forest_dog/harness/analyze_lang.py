#!/usr/bin/env python3
"""analyze_lang.py: tables for the language-goal runs of vlcl.py (forest_ground_lang_v1).

python analyze_lang.py RUNDIR... [--ref ARM] [--out FILE.md]
  success per arm, pooled and per family, with 95 % trail-cluster bootstrap CIs (10 000 resamples over trails);
  paired differences against --ref (same trail, family, ep, rep); outcome categories; for language-goal envs the
  grounding outcome (target committed, distance of the estimate to the true target, branch chosen); for event runs
  (lang.events speech) command-to-behaviour latency (end of utterance -> first action from the command's goal),
  failures in the event window (utterance onset .. end + 10 s) and actions taken on false onsets.
"""
import argparse, glob, json, math, os
from collections import Counter, defaultdict
import numpy as np


def load(dirs):
    R = []
    for d in dirs:
        for f in sorted(glob.glob(os.path.join(d, "**", "*.jsonl"), recursive=True)):
            for l in open(f):
                try:
                    r = json.loads(l)
                except Exception:
                    continue
                if r.get("env_variant") == "forest_ground_lang_v1":
                    R.append(r)
    return R


def boot(by_trail, n=10000, seed=0):
    """by_trail: {trail: [values]} -> mean, (lo, hi) of the trail-cluster bootstrap of the pooled mean"""
    keys = sorted(by_trail); g = np.random.default_rng(seed)
    S = np.array([sum(by_trail[k]) for k in keys], float); N = np.array([len(by_trail[k]) for k in keys], float)
    m = S.sum() / max(1, N.sum())
    if len(keys) < 2:
        return m, (float("nan"), float("nan"))
    idx = g.integers(0, len(keys), (n, len(keys)))
    b = S[idx].sum(1) / np.maximum(1, N[idx].sum(1))
    return m, (float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5)))


def key(r):
    return (r["trail_seed"], r["family"], r["ep"], r["rep"])


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("dirs", nargs="+"); ap.add_argument("--ref", default=None); ap.add_argument("--out", default=None)
    a = ap.parse_args()
    R = load(a.dirs); L = []
    arms = sorted(set(r["arm"] for r in R), key=lambda x: [r["arm"] for r in R].index(x))
    P = lambda *s: L.append(" ".join(str(x) for x in s))
    P(f"# language-goal runs: {len(R)} episodes, {len(set(r['trail_seed'] for r in R))} trails, arms {arms}\n")
    P("| arm | n | success [95 % CI] | goto | follow | fork | stop | outcomes |"); P("|---|---|---|---|---|---|---|---|")
    for arm in arms:
        rs = [r for r in R if r["arm"] == arm]
        bt = defaultdict(list)
        for r in rs: bt[r["trail_seed"]].append(float(r["success"]))
        m, (lo, hi) = boot(bt)
        fam = {}
        for f in ("goto", "follow", "fork", "stop"):
            x = [r["success"] for r in rs if (r.get("lang") or {}).get("cfg", {}).get("cmd") == "stop"] if f == "stop" else \
                [r["success"] for r in rs if r["family"] == f and (r.get("lang") or {}).get("cfg", {}).get("cmd", "episode") != "stop"]
            fam[f] = f"{np.mean(x):.3f} ({len(x)})" if x else "-"
        oc = Counter(r["outcome"] for r in rs)
        P(f"| {arm} | {len(rs)} | {m:.3f} [{lo:.3f}, {hi:.3f}] | {fam['goto']} | {fam['follow']} | {fam['fork']} | {fam['stop']} | {dict(oc.most_common())} |")
    if a.ref:
        P(f"\n## paired differences vs {a.ref} (same trail / family / ep / rep)\n")
        P("| arm | pairs | diff [95 % CI] |"); P("|---|---|---|")
        ref = {key(r): r for r in R if r["arm"] == a.ref}
        for arm in arms:
            if arm == a.ref: continue
            bt = defaultdict(list)
            for r in R:
                if r["arm"] == arm and key(r) in ref:
                    bt[r["trail_seed"]].append(float(r["success"]) - float(ref[key(r)]["success"]))
            if bt:
                m, (lo, hi) = boot(bt)
                P(f"| {arm} | {sum(len(v) for v in bt.values())} | {m:+.3f} [{lo:+.3f}, {hi:+.3f}] |")
    LR = [r for r in R if r.get("lang")]
    if LR:
        P("\n## language component\n")
        P("| arm | n | intent ok | target committed | estimate error m (median) | branch ok (fork) | latency s p50 / p90 (events) | fail in event window | false onsets / actions |")
        P("|---|---|---|---|---|---|---|---|---|")
        for arm in arms:
            rs = [r for r in LR if r["arm"] == arm]
            if not rs: continue
            iok, com, err, bok, lat, fw, fo, fa = [], [], [], [], [], [], 0, 0
            for r in rs:
                g = r["lang"]
                ints = [e for e in g.get("events", []) if e[1] == "intent" and e[-1] == "cmd"]
                want = "stop" if g["cfg"].get("cmd") == "stop" else r["family"]
                if ints: iok.append(ints[0][2] == want)
                if want in ("goto", "follow", "fork"):
                    com.append(g.get("target_est") is not None)
                    if g.get("target_est") is not None and r.get("target_xy"):
                        err.append(math.dist(g["target_est"], r["target_xy"]))
                if want == "fork": bok.append(g.get("branch_chosen") == r["branch"])
                if g.get("latency_s") is not None and g["cfg"].get("events") == "speech": lat.append(g["latency_s"])
                if "fail_in_window" in g: fw.append(g["fail_in_window"])
                fo += sum(1 for u in g.get("utts", []) if u["kind"] == "false"); fa += g.get("false_actions", 0)
            f = lambda x: f"{np.mean(x):.3f} ({len(x)})" if x else "-"
            P(f"| {arm} | {len(rs)} | {f(iok)} | {f(com)} | {np.median(err):.2f} | {f(bok)} | "
              + (f"{np.percentile(lat, 50):.2f} / {np.percentile(lat, 90):.2f} ({len(lat)})" if lat else "-")
              + f" | {f(fw)} | {fo} / {fa} |" if err else
              f"| {arm} | {len(rs)} | {f(iok)} | {f(com)} | - | {f(bok)} | "
              + (f"{np.percentile(lat, 50):.2f} / {np.percentile(lat, 90):.2f} ({len(lat)})" if lat else "-") + f" | {f(fw)} | {fo} / {fa} |")
    txt = "\n".join(L) + "\n"
    print(txt)
    if a.out:
        open(a.out, "w").write(txt)


if __name__ == "__main__":
    main()
