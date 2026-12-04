#!/usr/bin/env python3
"""Parity of the canonical walker (runtime/walker: the plan interpreter built with exec/interp/xw_interp.c) with the
interpreter's legacy mm walker (the legacy interpreter walker), same ModelBlaster sources, real IR models on the reference kernels.

For each table (gated static-cyclic multi-model with teams on both kinds, a cross-kind job, an S8 lane node and a
synthetic node; and a one-shot ungated table) both binaries run the same models file and must give:
  1. byte-identical --dump outputs of every model (the last job's outputs);
  2. the same dispatch order: per walker (master hart or lane), the same sequence of (entry, epoch, status);
  3. the walker semantics: no record missing, every edge respected (start >= predecessor's end), no root released
     before its gate (start >= t0 + epoch H + start_ms), all statuses 0; MMMODEL / UNIT lines identical.
Gate lag statistics (start - gate) of both are printed for comparison.

  python3 test_parity_legacy.py CANON_BIN REF_BIN MODELS_DIR WORKDIR [--rounds N]
MODELS_DIR holds models.txt (lines: loco ddpm, dronet run, mlp run, sa synth) and the files it names."""
import argparse
import collections
import filecmp
import os
import re
import subprocess
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "tools"))
import xw_table as xt  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("canon"); ap.add_argument("ref"); ap.add_argument("models"); ap.add_argument("work")
ap.add_argument("--rounds", type=int, default=2)
ap.add_argument("--lane16", action="store_true", help="write lane lists as 16 + h (the A16a form; legacy walkers of the vsros-a9-k3 / k3-kern-m5 line read only that)")
A = ap.parse_args()
os.makedirs(A.work, exist_ok=True)
MF = os.path.join(A.models, "models.txt")
fails = []


def run(binary, tables, tag, extra=()):
    out = os.path.join(A.work, tag)
    p = subprocess.run([binary, "mm", "--models", MF, "--tables", ",".join(tables), "--out", out, "--dump", out, *extra],
                       capture_output=True, text=True, timeout=3600, cwd=A.models)
    if p.returncode:
        print(p.stdout[-2000:], p.stderr[-2000:])
        fails.append(f"{tag} rc={p.returncode}")
    return p, out


def units(binary):
    p = subprocess.run([binary, "mm", "--models", MF, "--kinds", "XA", "--units", "--out", os.path.join(A.work, "u")],
                       capture_output=True, text=True, timeout=600, cwd=A.models)
    nu = {m.group(1): int(m.group(2)) for m in re.finditer(r"^MMMODEL (\S+) units=(\d+)", p.stdout, re.M)}
    lines = [l for l in p.stdout.splitlines() if l.startswith(("MMMODEL", "UNIT", "ROWINV"))]
    return nu, lines


E = xt.Entry
nu, ul_c = units(A.canon)
_, ul_r = units(A.ref)
print("units:", nu)
# the per-kind preparations run on different walker threads, so the ROWINV lines of the two kinds may come in either
# order (in both binaries): compare as sorted lists
if sorted(ul_c) != sorted(ul_r):
    fails.append("MMMODEL/UNIT lines differ")

# calibration: every model whole, width 1 on hart 0, one-shot
cal = os.path.join(A.work, "cal.txt")
models = [m for m in ["loco", "dronet", "mlp", "sa"] if m in nu]   # loco optional (slow on emulators)
ents = [E(id=i, node=m, inst=0, group=0, job=i, u0=0, u1=nu[m], cpus=[0], start=0.0, dur=1.0, rem=1.0, rel=0.0,
          dl=1e6, root=True, preds=[(i - 1, 0)] if i else []) for i, m in enumerate(models)]
xt.write_table(cal, 0.0, 3, 0, 0.0, [(m, m, 1e6, 1e6) for m in models], len(models), ents)
_, o = run(A.canon, [cal], "cal")
rows = xt.trace_rows(o + ".0.csv")
dur = {}
for m in models:
    d = sorted((int(r["end_ns"]) - int(r["start_ns"])) / 1e6 for r in rows if r["node"] == m)
    dur[m] = d[len(d) // 2]
print("calibration ms (width 1):", {k: round(v, 2) for k, v in dur.items()})


def gated_table(path, seed_shift=0):
    """H: one loco job (3 groups: X team of 2 -> A team of 4 -> X solo), 2 dronet jobs (2 groups: A solo, X team of
    4), 4 mlp jobs on the S8 lane of hart 1, 2 sa jobs on harts 8-9 (team of 2). Cross-job edges: each node's job k
    after its job k-1 (epoch offset 1 across the hyperperiod)."""
    H = 3.0 * (dur.get("loco", 0.0) + 2 * dur["dronet"] + 4 * dur["mlp"] + 2 * dur["sa"]) + 5.0
    nd = nu["dronet"]
    ents, last, job = [], {}, 0
    def add(node, inst, groups, start, P):
        nonlocal job
        first = len(ents)
        for g, (u0, u1, cpus) in enumerate(groups):
            preds = [(len(ents) - 1, 0)] if g else []
            ents.append(E(id=len(ents), node=node, inst=inst, group=g, job=job, u0=u0, u1=u1, start=start, dur=1.0,
                          rem=1.0, rel=start, dl=start + P, root=(g == 0), cpus=cpus, preds=preds))
        job += 1
        return first, len(ents) - 1
    order = []
    if "loco" in nu:
        nl = nu["loco"]
        c1, c2 = nl // 3, 2 * nl // 3
        order.append(("loco", 0, [(0, c1, [2, 3]), (c1, c2, [8, 9, 10, 11]), (c2, nl, [2])], 0.0, H))
    for k in range(2):
        order.append(("dronet", k, [(0, nd // 2, [12]), (nd // 2, nd, [4, 5, 6, 7])], k * H / 2, H / 2))
    for k in range(4):
        order.append(("mlp", k, [(0, nu["mlp"], [1])], k * H / 4, H / 4))
    for k in range(2):
        order.append(("sa", k, [(0, nu["sa"], [8, 9])], k * H / 2 + seed_shift, H / 2))
    order.sort(key=lambda x: x[3])
    insts = {}
    for node, inst, groups, start, P in order:
        f, l = add(node, inst, groups, start, P)
        insts[(node, inst)] = (f, l)
    n_inst = collections.Counter(n for n, _ in insts)
    for (node, inst), (f, l) in insts.items():
        _, pl = insts[(node, (inst - 1) % n_inst[node])]
        ents[f].preds.append((pl, 1 if inst == 0 else 0))
    nodes = ([("loco", "loco", H, H)] if "loco" in nu else []) + [("dronet", "dronet", H / 2, H / 2),
             ("mlp", "mlp", H / 4, H / 4), ("sa", "sa", H / 2, H / 2)]
    xt.write_table(path, H, 6, 1, 0.0, nodes, job, ents, lanes={"mlp": 1})
    if A.lane16:
        t = open(path).read().splitlines()
        t = [f"l {int(l.split()[1]) - 16} " + " ".join(l.split()[2:]) if l.startswith("l ") and int(l.split()[1]) >= 32 else l
             for l in t]
        open(path, "w").write("\n".join(t) + "\n")
    return H


T1 = os.path.join(A.work, "gated.txt")
H = gated_table(T1)
# one-shot ungated: the same entries, epochs 1, hyper 0 (FireSim-style one pass, cross-epoch edges inactive)
T2 = os.path.join(A.work, "oneshot.txt")
txt = open(T1).read().splitlines()
txt = [re.sub(r"^hyper_ms \S+ epochs \d+ warm \d+", "hyper_ms 0.000000 epochs 1 warm 0", l) for l in txt]
open(T2, "w").write("\n".join(txt) + "\n")
print(f"gated table H={H:.2f} ms, 6 epochs; one-shot table")


def per_walker(T, rows):
    lane_nodes = {i for i, n in enumerate(T["nodes"]) if n["lane"]}
    seq = collections.defaultdict(list)
    for r in sorted(rows, key=lambda r: int(r["start_ns"])):
        e = T["ents"][int(r["entry"])]
        key = ("lane" if e["node"] in lane_nodes else "hart", e["cpus"][0])
        seq[key].append((int(r["entry"]), int(r["epoch"]), int(r["status"])))
    return dict(seq)


for rnd in range(A.rounds):
    for tab in (T1, T2):
        T = xt.read_table(tab)
        res = {}
        for name, b in (("canon", A.canon), ("ref", A.ref)):
            tag = f"{name}_{os.path.basename(tab)[:-4]}_{rnd}"
            p, o = run(b, [tab], tag)
            rows = xt.trace_rows(o + ".0.csv")
            bad, n = xt.check_trace(T, rows)
            lags = sorted(xt.gate_lags(T, rows))
            st = collections.Counter(r["status"] for r in rows)
            res[name] = (o, per_walker(T, rows), bad, n, lags, st, p.stdout)
            lagtxt = (f"gate lag us min={lags[0] / 1e3:.1f} med={lags[len(lags) // 2] / 1e3:.1f} "
                      f"max={lags[-1] / 1e3:.1f} early={sum(l < 0 for l in lags)}") if lags else "ungated"
            print(f"{tag}: records={n} order_violations_or_missing={bad} status={dict(st)} {lagtxt}")
            if bad or set(st) != {"0"} or (lags and lags[0] < 0):
                fails.append(f"{tag} semantics")
        for m in [x for x in ("loco", "dronet", "mlp") if x in nu]:
            a, b = f"{res['canon'][0]}.{m}.out", f"{res['ref'][0]}.{m}.out"
            same = filecmp.cmp(a, b, shallow=False)
            print(f"  dump {m}: {'byte-identical' if same else 'DIFFERENT'} ({os.path.getsize(a)} B)")
            if not same:
                fails.append(f"dump {m} {tab} round {rnd}")
        if res["canon"][1] != res["ref"][1]:
            fails.append(f"dispatch order {tab} round {rnd}")
            print("  per-walker dispatch order DIFFERS")
        else:
            print(f"  per-walker dispatch order identical ({len(res['canon'][1])} walkers)")
        sy = [re.findall(r"^SYNTH .*$", res[k][6], re.M) for k in ("canon", "ref")]
        if sy[0] != sy[1] or any("bad_items=0" not in l for l in sy[0]):
            fails.append(f"synth {tab}")
print("PARITY_K3MM", "OK" if not fails else f"FAILED {fails}")
sys.exit(1 if fails else 0)
