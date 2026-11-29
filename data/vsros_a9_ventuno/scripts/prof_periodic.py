#!/usr/bin/env python3
"""A12 periodic-form profiles (REPORT 14: one job per period, as the walker meets a periodic release after an idle
gap) for the A9 walker. One table per (network, kind, width): hyper = period P, the job root gated at 0 in every epoch,
EPOCHS jobs (first WARM dropped by profparse). P = 250 ms (REPORT 14.3) for jobs up to 125 ms back to back, else
2 x the back-to-back job time rounded up to 50 ms (still one job per period, idle half the period); long jobs use fewer
epochs. Cores per kind from VQ_A9_CORES (the solver's core set: proxy cores removed).

  prof_periodic.py tables BATCH NETS(comma) WIDTHS(e.g. B=1+2+3,L=1+2+4,H=1)   -> profile/periodic/BATCH/{models.txt,
                                                                                  groups.json, tables/, tables.list}
  prof_periodic.py parse BATCH                                                 -> profile/periodic/BATCH/profile.json
"""
import json, math, os, sys

A = "/scratch2/dima/vsros_sweep/a9_ventuno"
os.environ["VQ_A9"] = "1"
sys.path.insert(0, f"{A}/scripts")
sys.path.insert(0, f"{A}/modelblaster/harness_k3ir")
import mk_a9  # noqa: E402
import mm_tools as mt  # noqa: E402
import vq_tools as vt  # noqa: E402

cmd, batch = sys.argv[1], sys.argv[2]
W = f"{A}/profile/periodic/{batch}"
if cmd == "tables":
    nets, widths = sys.argv[3].split(","), {k: [int(x) for x in v.split("+")] for k, v in
                                            (t.split("=") for t in sys.argv[4].split(","))}
    os.makedirs(f"{W}/tables", exist_ok=True)
    if all(n in ("loco", "viplanner", "da2_depth", "clipseg") for n in nets):
        import shutil
        shutil.copy(f"{A}/walker/legged_nav.models", f"{W}/models.txt")
        shutil.copy(f"{A}/walker/legged_nav.groups.json", f"{W}/groups.json")
    else:
        mk_a9.mk_models(f"_pp_{batch}", nets=nets)
        os.replace(f"{A}/walker/_pp_{batch}.models", f"{W}/models.txt")
        os.replace(f"{A}/walker/_pp_{batch}.groups.json", f"{W}/groups.json")
    groups = json.load(open(f"{W}/groups.json"))
    b2b = json.load(open(f"{A}/profile/profile.json"))
    names = []
    for n in nets:
        for kind, ws in widths.items():
            mk = vt.resolve(groups, n, kind)
            if mk is None or (kind in "HG" and f"{n}@{kind}" not in groups):
                continue
            for w in ws:
                cpus = (vt.CORES[kind][:w] if kind in vt.CORES else list(range(vt.BASE[kind], vt.BASE[kind] + w)))
                ref = b2b.get(n, {}).get(kind, {})
                t = sum(ref[str(w)]) if str(w) in ref else max((sum(v) for v in ref.values()), default=10.0)
                P = 250.0 if t <= 125.0 else 50.0 * math.ceil(2 * t / 50.0)
                E, Wm = (12, 2) if P <= 1000 else (5, 1)
                gr = groups[mk]["groups"]
                ents = mt.chain_entries(n, gr, cpus, start=0.0, period=P, D=P, root_gate=True)
                ents[0].preds = [(len(gr) - 1, 1)]
                name = f"prof_{n}_{kind}{w}"
                mt.write_table(f"{W}/tables/{name}.txt", P, E, Wm, 0.0, [(n, n, P, P)], 1, ents,
                               comment=f"A12 periodic profile {n} on {kind}{w} (cpus {cpus}), one job per {P} ms")
                names.append(f"tables/{name}.txt")
    open(f"{W}/tables.list", "w").write(",".join(names) + "\n")
    print(",".join(names))
elif cmd == "parse":
    tabs = open(f"{W}/tables.list").read().strip().split(",")
    P = vt.profparse([f"{W}/{t}" for t in tabs], f"{W}/tr")
    json.dump(P, open(f"{W}/profile.json", "w"), indent=1)
    print({n: {k: {w: round(sum(v), 3) for w, v in d.items()} for k, d in x.items()} for n, x in P.items()})
