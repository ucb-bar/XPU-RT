#!/usr/bin/env python3
"""power-pareto: one board-run set of Pareto points (mk_run.sh job, analyze_pp.py analysis).
Steady points: each table SECS seconds, the sequence interleaving the points twice (A B C A B C) so slow idle drift
spreads over all; command points: BASE (the mode table) 1.2 s, then the command table (one epoch), REP times each.
  pp_set.py SET steady KEY=TABLE ... [--secs 8]
  pp_set.py SET cmd BASE_TABLE KEY=CMD_TABLE ... [--rep 3]
-> stage/tabs/SET/{tables, list.txt, seq.json, seq.txt}"""
import json, os, shutil, sys
sys.path.insert(0, "/scratch2/dima/power_pareto/XPU-RT/runtime/walker/tools")
import xw_table as xt

V = "/scratch2/dima/power_pareto"


def main():
    st, kind = sys.argv[1], sys.argv[2]
    args, skip = [], False
    for a in sys.argv[3:]:
        if skip:
            skip = False; continue
        if a.startswith("--"):
            skip = True; continue
        args.append(a)
    secs = float(sys.argv[sys.argv.index("--secs") + 1]) if "--secs" in sys.argv else 8.0
    rep = int(sys.argv[sys.argv.index("--rep") + 1]) if "--rep" in sys.argv else 3
    d = f"{V}/stage/tabs/{st}"
    os.makedirs(d, exist_ok=True)
    tabs, phases, seq, ne = [], [], [], 0
    if kind == "steady":
        pts = [a.split("=", 1) for a in args]
        for k, p in pts:
            tabs.append(f"{k}.table"); shutil.copy(p, f"{d}/{k}.table")
        for r in range(2):
            for i, (k, p) in enumerate(pts):
                H = xt.read_table(p)["hyper_ms"]
                n = max(1, int(round(secs * 1000 / H)))
                seq.append(f"{i}:{n}"); ne += n; phases.append([k, k])
    else:
        base, pts = args[0], [a.split("=", 1) for a in args[1:]]
        tabs.append("base.table"); shutil.copy(base, f"{d}/base.table")
        Hb = xt.read_table(base)["hyper_ms"]
        nb = max(1, int(round(1200 / Hb)))
        for k, p in pts:
            tabs.append(f"{k}.table"); shutil.copy(p, f"{d}/{k}.table")
        for r in range(rep):
            for i, (k, p) in enumerate(pts):
                seq.append(f"0:{nb}"); ne += nb; phases.append(["B", "base"])
                seq.append(f"{i + 1}:1"); ne += 1; phases.append([k + "C" if not k.endswith("C") else k, k])
        seq.append(f"0:{nb}"); ne += nb; phases.append(["B", "base"])
    open(f"{d}/list.txt", "w").write(",".join(tabs) + "\n")
    json.dump({"members": [st], "tables": tabs, "seq": ",".join(seq), "phases": phases, "epochs": ne}, open(f"{d}/seq.json", "w"), indent=1)
    open(f"{d}/seq.txt", "w").write(f"{','.join(seq)} {ne}\n")
    est = 0.0
    for item in seq:
        ti, n = map(int, item.split(":"))
        est += n * xt.read_table(f"{d}/{tabs[ti]}")["hyper_ms"] / 1000
    print(st, len(tabs), "tables", ne, "epochs", round(est, 1), "s")


if __name__ == "__main__":
    main()
