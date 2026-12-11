#!/usr/bin/env python3
"""mk_k3loco.py OUTDIR [--only mpc] [--stu-units N] [--emap-ms 4] [--stu-ms 4.6]: the loco-hybrid K3 mode tables for the
XPU-RT walker's mode run (k3-rocky), one MMTABLE per mode of the Isaac runner's v4 table (isaac_hybrid.py MODES_V4,
mode index = its ORDER), and the walker models file. Written directly, not solved: M3's MPC is longer than its 20 ms
period on the K3 (26 ms on 8 X100), which a CP-SAT solve rejects; it runs anyway and the trace records the overrun.

  mode  name        student (A100 8-15)  map (emap, A100 15)  gmpc MPC (X100 0-7)           H
  0     M0_blind    50 Hz                -                    -                             20 ms
  1     M0_look     50 Hz                5 Hz                 -                             200 ms
  2     M1_watch    50 Hz                10 Hz                N128 H25 D1, shadow, 10 Hz    100 ms
  3     M2_mpc_lo   50 Hz                10 Hz                N256 H25 D2, 50 Hz            100 ms
  4     M3_mpc_hi   50 Hz                10 Hz                N256 H25 D4, 50 Hz            100 ms

Within a tick: the map update (when due) and the MPC plan start at the tick; the student starts after that tick's map
update (table start = tick + --emap-ms, and the map entry is its pred), deadline the tick's end. MPC deadline = release + --mpc-dl-periods (2) periods: with the walker's --shed 1 a
plan that cannot finish by then is dropped (status 2) instead of queueing, so M3 at 50 Hz misses (response > 20 ms)
without an unbounded backlog; the Gantt counts misses against the period itself. Every node's instance waits for its previous instance (in the next hyperperiod: the
last instance of the one before, eoff 1). Deadlines = periods. Durations are the REPORT numbers (gates only use starts).
--only mpc: the MPC node alone (for the gmpc form check); models: mpc1 / mpc2 / mpc3 gmpc ih (req/<cfg>.open.bin +
.reqs.bin), map emap emap/frames_106x60.bin 101 0.04 6 (the runner's map: 4 m at 0.04, fill 6), stu ddpm (the ported
stairs 1b fp16 student as load: stairs/pk_fp16, eval/win_2.bin sched_2.bin temb.bin; with --stu ft3 the ft_T3 port,
ft3/pk_fp16 or pk_int8, as the wire model `stu`)."""
import argparse, os

ap = argparse.ArgumentParser(); ap.add_argument("out"); ap.add_argument("--only", default=None)
ap.add_argument("--stu-units", type=int, default=373, help="unit count of the student ddpm model (MMMODEL stu units=; 373 for both the stairs 1b and ft_T3 ports: 2 steps of the same graph). Fewer runs a partial job")
ap.add_argument("--emap-ms", type=float, default=3.1); ap.add_argument("--stu-ms", type=float, default=4.6)
ap.add_argument("--epochs", type=int, default=50)
ap.add_argument("--stu", default="stairs", choices=["stairs", "ft3"],
                help="stairs: the ported stairs 1b student as load (recorded inputs); ft3: the runner's ft_T3 student (ft3/pk_PREC) as "
                     "a live f32 wire model: the host sends cond | x_T | noise per tick and applies the board's chunk")
ap.add_argument("--stu-prec", default="fp16", choices=["fp16", "int8"])
ap.add_argument("--mpc-dl-periods", type=float, default=2.0, help="MPC entry deadline (the walker's --shed drop point) in periods")
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
X100, A100, MAPCPU = list(range(8)), list(range(8, 16)), [15]
MPC_MS = {"mpc1": 1.9 * 26.0 / 14.6, "mpc2": 13.3, "mpc3": 26.0}   # K3 8 X100 (REPORT section 2; N128 D1 scaled)
MPC_CFG = {"mpc1": "N128_H25_D1", "mpc2": "N256_H25_D2", "mpc3": "N256_H25_D4"}
MODES = [("M0_blind", 20.0, None, None, None), ("M0_look", 200.0, 200.0, None, None),
         ("M1_watch", 100.0, 100.0, "mpc1", 100.0), ("M2_mpc_lo", 100.0, 100.0, "mpc2", 20.0),
         ("M3_mpc_hi", 100.0, 100.0, "mpc3", 20.0)]


def table(H, pmap, mpc, pmpc):
    nodes, ents = [], []              # nodes: (name, model, period); ents: dict
    def node(name, model, P):
        nodes.append((name, model, P)); return len(nodes) - 1
    only = set(a.only.split(",")) if a.only else {"stu", "map", "mpc"}
    use_stu = "stu" in only
    use_map = pmap and "map" in only
    use_mpc = mpc and "mpc" in only
    nm = node("map", "map", pmap) if use_map else None
    nc = node("mpc", mpc, pmpc) if use_mpc else None
    ns = node("stu", "stu", 20.0) if use_stu else None
    def add(n, inst, t, dur, P, cpus, units, preds, dl=None):
        ents.append(dict(node=n, inst=inst, start=t, dur=dur, P=P, cpus=cpus, units=units, preds=preds, dl=t + (dl or P)))
        return len(ents) - 1
    last = {}
    for k in range(int(round(H / 20.0))):
        t = 20.0 * k
        mi = None
        if use_map and abs(t / pmap - round(t / pmap)) < 1e-9:
            i = int(round(t / pmap)); mi = add(nm, i, t, a.emap_ms, pmap, MAPCPU, 1, [])
            last.setdefault("map", []).append(mi)
        if use_mpc and abs(t / pmpc - round(t / pmpc)) < 1e-9:
            i = int(round(t / pmpc)); last.setdefault("mpc", []).append(add(nc, i, t, MPC_MS[mpc], pmpc, X100, 1, [], a.mpc_dl_periods * pmpc))
        if use_stu:
            ts = t + (a.emap_ms if mi is not None else 0.0)   # after this tick's map update (also its pred)
            e_ = add(ns, k, ts, a.stu_ms, 20.0, A100, a.stu_units or 1, [(mi, 0)] if mi is not None else [])
            ents[e_]["dl"] = t + 20.0
            last.setdefault("stu", []).append(e_)
    for lst in last.values():                 # chain each node's instances, across the hyperperiod too
        for j, e in enumerate(lst):
            ents[e]["preds"].append((lst[j - 1], 0) if j else (lst[-1], 1))
    lines = [f"MMTABLE 1\nhyper_ms {H:.6f} epochs {a.epochs} warm 0 dur_s 0.000\nnodes {len(nodes)}"]
    lines += [f"node {n} {m} {P:.6f} {P:.6f}" for n, m, P in nodes]
    lines.append(f"jobs {len(ents)} entries {len(ents)}")
    for i, e in enumerate(ents):
        pr = " ".join(f"{p} {o}" for p, o in e["preds"])
        lines.append(f"e {i} {e['node']} {e['inst']} 0 {i} 0 {e['units']} {e['start']:.6f} {e['dur']:.6f} {e['dur']:.6f} "
                     f"{e['start']:.6f} {e['dl']:.6f} 1 {len(e['cpus'])} {' '.join(map(str, e['cpus']))} "
                     f"{len(e['preds'])} {pr}".rstrip())
    harts = sorted({c for e in ents for c in e["cpus"]})
    lines.append(f"lists {len(harts)}")
    for h in harts:
        ids = sorted((i for i, e in enumerate(ents) if h in e["cpus"]), key=lambda i: (ents[i]["start"], i))
        lines.append(f"l {h} {len(ids)} " + " ".join(map(str, ids)))
    return "\n".join(lines) + "\n", len(ents)


names = []
for i, (name, H, pmap, mpc, pmpc) in enumerate(MODES):
    txt, n = table(H, pmap, mpc, pmpc)
    if n == 0: print(f"mode {i} {name}: no entries with --only {a.only}, not written"); continue
    p = os.path.join(a.out, f"m{i}_{name}.table"); open(p, "w").write(txt); names.append(p)
    print(f"mode {i} {name}: H {H:.0f} ms, {n} entries -> {p}")
models = [f"model {m} gmpc ih req/{c}.open.bin req/{c}.reqs.bin" for m, c in MPC_CFG.items()]
if a.only != "mpc":
    sd = "stairs" if a.stu == "stairs" else "ft3"
    models += ["model map emap emap/frames_106x60.bin 101 0.04 6",
               f"model stu ddpm 1 1 {sd}/pk_{a.stu_prec} {sd}/eval/win_2.bin {sd}/eval/sched_2.bin {sd}/eval/temb.bin"]
K, P = 6, 61 * 61                                     # hnode 5, patch 61 x 61; emap 106 x 60, n 101
spec = [f"serve mpc in 1 req:1x{37 + P + 8 + K * 12} out 1 y:1x{K * 12 + 12} models mpc1,mpc2,mpc3 f32 any",
        f"serve map in 1 frame:1x{16 + 106 * 60} out 1 m:1x{2 * 101 * 101 + 5} models map f32"]
if a.stu == "ft3" and a.only != "mpc":                 # cond 8 x 45 | x_T 16 x 12 | noise 2 x 16 x 12 -> final x 16 x 12 (normalised)
    spec.append(f"serve stu in 1 rec:1x{8 * 45 + 192 + 2 * 192} out 1 x:1x192 models stu f32")
open(os.path.join(a.out, "serve_spec.txt"), "w").write("# k3-rocky loco walker serve spec (--serve-periodic with the mode tables)\n" + "\n".join(spec) + "\n")
open(os.path.join(a.out, "models.txt"), "w").write("# k3-rocky loco-hybrid walker models (paths relative to the run directory)\n" + "\n".join(models) + "\n")
print("tables:", ",".join(names))
