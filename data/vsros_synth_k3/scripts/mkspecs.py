#!/usr/bin/env python3
"""vsros_sweep K3 synthetic families legged_nav / legged_vla (PREDECLARE amendment S2).

Writes specs/<fam>.json (XPU-RT group-level spec: aperiodic member without period; no edges: the networks are
independent tasks for this comparison), specs/<fam>_table.json (the same with the aperiodic member given
period = window = H and one instance, and hyperperiod_ms = table epoch length, for mm_tools sched_to_table only),
and results/placement.json (ROS 2 arm core blocks by the k3_stacks c1 rule, extended for the aperiodic member).

Profiles: k3_mmkopt group profiles (work/gen_iso, k3-mm-kernopt kernels), the solver's own inputs.
H = max(1000 ms, 1.3 x single-core serial time of the aperiodic member on its fastest kind);
num_instances = ceil(H / period).
"""
import csv, glob, json, math, os
K = "/scratch2/dima/vsros_sweep/k3_synth"
GEN = "/scratch2/dima/k3_mmkopt/work/gen_iso"
FJ = json.load(open("/scratch2/dima/vsros_sweep/synthetic/families.json"))
NODE = {"loco": "loco", "viplanner": "viplanner", "da2_depth": "da2_depth_2hz", "clipseg": "clipseg",
        "smolvla": "smolvla"}   # family network -> profiled node name (gen_iso)
MODEL = {"loco": "loco", "viplanner": "vipl", "da2_depth_2hz": "da2", "clipseg": "clip", "smolvla": "svla"}
HW = {"X": "ime_k3_x100", "A": "ime_k3_a100"}
TOPO = {1: "topo_0", 2: "topo_0_1", 4: "topo_0_1_2_3", 8: "topo_0_1_2_3_4_5_6_7"}


def prof(n, k, w):
    f = glob.glob(f"{GEN}/profile/{HW[k]}/spacemit_k3/{n}/*/*/{TOPO[w]}/results.csv")
    return sum(float(r["mean_time_ns"]) for r in csv.DictReader(open(f[0]))) / 1e6


def c1(per, aper):
    """k3_stacks mkspecs.c1_partition: periodic nodes by rate, highest first; narrowest aligned block of the kind
    faster at 8 cores with time <= 0.8 D, else the other kind. A periodic node that fits nowhere takes the widest
    free aligned block of its faster kind (instruction 2026-11-29). The aperiodic member (no deadline) last: the
    free aligned block with the smallest profiled time, either kind."""
    free = {"X": list(range(8)), "A": list(range(8, 16))}
    base = {"X": 0, "A": 8}
    part, notes = {}, []

    def blocks(k, w):
        for s0 in range(0, 8, w):
            b = [base[k] + c for c in range(s0, s0 + w)]
            if all(c in free[k] for c in b):
                yield b
    for n, hz, D in sorted(per, key=lambda x: -x[1]):
        kinds = sorted("XA", key=lambda k: prof(n, k, 8))
        pl = None
        for k in kinds:
            for w in (1, 2, 4, 8):
                if prof(n, k, w) > 0.8 * D:
                    continue
                b = next(blocks(k, w), None)
                if b:
                    pl = (k, b); break
            if pl:
                break
        if not pl:
            k = kinds[0]
            for w in (8, 4, 2, 1):
                b = next(blocks(k, w), None)
                if b:
                    pl = (k, b); break
            notes.append(f"{n}: does not fit the c1 rule; widest free block of its faster kind")
        part[n] = pl
        for c in pl[1]:
            free[pl[0]].remove(c)
    best = None
    for k in "XA":
        for w in (8, 4, 2, 1):
            b = next(blocks(k, w), None)
            if b and (best is None or prof(aper, k, w) < best[2]):
                best = (k, b, prof(aper, k, w))
    if best is None:
        raise SystemExit("no free core for the aperiodic member")
    part[aper] = (best[0], best[1])
    notes.append(f"{aper} (aperiodic, no deadline): free aligned block with the smallest profiled time")
    return part, notes


def main():
    allp = {}
    for fam in ("legged_nav", "legged_vla"):
        nets = FJ[fam]["networks"]
        aper = [NODE[n] for n, v in nets.items() if v.get("aperiodic")]
        assert len(aper) == 1
        a = aper[0]
        ser = min(prof(a, k, 1) for k in "XA")
        H = round(max(1000.0, 1.3 * ser), 3)
        per = [(NODE[n], v["rate_hz"], v["deadline_ms"]) for n, v in nets.items() if not v.get("aperiodic")]
        out = {}
        i = 0
        for n, hz, D in sorted(per, key=lambda x: -x[1]):
            T = 1000.0 / hz
            out[n] = {"id": i, "identifier": n,
                      "dispatch_deps_path": f"gen/vmfb/{n}/spacemit_k3/rvv_k3/{n}.int8/{n}.int8_dispatch_graph.json",
                      "period": T, "window_duration": float(D), "num_instances": math.ceil(H / T - 1e-9)}
            i += 1
        out[a] = {"id": i, "identifier": a,
                  "dispatch_deps_path": f"gen/vmfb/{a}/spacemit_k3/rvv_k3/{a}.int8/{a}.int8_dispatch_graph.json"}
        spec = {"_comment": f"vsros_sweep synthetic family '{fam}' (PREDECLARE S2) on the K3 'full' config (8 X100 + 8 "
                            "A100), op-group dispatches of the k3ir multi-model walker (k3_mmkopt group profiles). No "
                            "edges: the networks are independent tasks for this comparison. Aperiodic member without "
                            "period. cpu_p = X100 (CPUs 0-7), cpu_e = A100 (CPUs 8-15).",
                "horizon_ms": H,
                "horizon_note": f"H = max(1000, 1.3 x {ser:.3f} ms) (single-core serial time of {a} on its fastest kind, "
                                "k3_mmkopt width-1 group profile sum); num_instances = ceil(H / period)",
                "hyperperiod_ms": H,
                "hardware": {"machines": {"cpu_p": 8, "cpu_e": 8},
                             "profile_hw": {"cpu_p": "ime_k3_x100", "cpu_e": "ime_k3_a100"},
                             "profile": {"target": "spacemit_k3", "topo_tag_override": False, "gen_root": "gen"},
                             "p_core_speedup": 1.0},
                "scheduler": {"random_seed": 42, "solver_verbosity": 1, "time_limit": 120, "cpsat_time_limit": 120.0,
                              "cpsat_workers": 4, "use_profiled": True, "prune_periodic": True,
                              "restrict_makespan_to_nonperiodic": True, "machine_combination_mode": "shard",
                              "enable_impls": False, "enforce_same_processor_combinations": True},
                "networks": out, "edges": [],
                "_rates": {n: nets[n] for n in nets}}
        os.makedirs(f"{K}/specs", exist_ok=True)
        json.dump(spec, open(f"{K}/specs/{fam}.json", "w"), indent=1)
        part, notes = c1(per, a)
        allp[fam] = {"H_ms": H, "aperiodic": a, "serial_ms": round(ser, 3),
                     "instances": {n: v.get("num_instances", 1) for n, v in out.items()},
                     "blocks": {n: {"kind": k, "cpus": b, "profiled_ms": round(prof(n, k, len(b)), 2)}
                                for n, (k, b) in part.items()}, "notes": notes}
        print(fam, json.dumps(allp[fam]))
    json.dump(allp, open(f"{K}/results/placement.json", "w"), indent=1)


if __name__ == "__main__":
    main()
