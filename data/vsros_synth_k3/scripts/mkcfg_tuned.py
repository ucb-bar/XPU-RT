#!/usr/bin/env python3
"""A6 tuned ROS 2 arm: placement by the PREDECLARE A6 rule (fastest-alone candidate over X100/A100 x width 1/2/4/8
aligned blocks, k3_mmkopt isolated group profiles summed per job; ties -> smaller width, then X100; longest preferred
time first; free block -> halve width on the same kind -> other kind's fastest free candidate -> share the preferred
block with the least assigned preferred time). Writes results/placement_tuned.json and board/up/cfg/<fam>.tuned."""
import json, sys
sys.path.insert(0, "/scratch2/dima/vsros_sweep/k3_synth/scripts")
from mkspecs import prof, NODE
K = "/scratch2/dima/vsros_sweep/k3_synth"
FJ = json.load(open("/scratch2/dima/vsros_sweep/synthetic/families.json"))
BASE = {"X": 0, "A": 8}
ARGS = {}   # k3ir args per network, as in the c1 configs (same builds and flags)
for f in ("legged_nav", "legged_vla"):
    for l in open(f"{K}/board/up/cfg/{f}.ros"):
        if not l.startswith("#") and " -- " in l:
            ARGS[l.split()[0]] = l.split(" -- ", 1)[1].strip()


def place(nodes):
    pref = {}
    for n in nodes:
        c = [(prof(n, k, w), w, 0 if k == "X" else 1, k) for k in "XA" for w in (1, 2, 4, 8)]
        t, w, _, k = min(c)
        pref[n] = (k, w, t)
    used = set(); out = {}; load = {}; notes = []

    def free_block(k, w):
        for s0 in range(0, 8, w):
            b = [BASE[k] + c for c in range(s0, s0 + w)]
            if not used & set(b):
                return b
    for n in sorted(nodes, key=lambda n: -pref[n][2]):
        k, w, t = pref[n]
        b, how = free_block(k, w), "preferred"
        ww = w
        while b is None and ww > 1 and any(BASE[k] + c not in used for c in range(8)):
            ww //= 2; b = free_block(k, ww); how = f"halved to width {ww}"
        if b is None:
            o = "A" if k == "X" else "X"
            cands = sorted((prof(n, o, x), x) for x in (1, 2, 4, 8) if free_block(o, x))
            if cands:
                b = free_block(o, cands[0][1]); how = f"other kind {o} width {cands[0][1]}"
        if b is None:
            blocks = [[BASE[k] + c for c in range(s0, s0 + w)] for s0 in range(0, 8, w)]
            b = min(blocks, key=lambda bl: (load.get(tuple(bl), 0.0), bl[0]))
            how = "no free core: shares the preferred block with the least assigned preferred time"
        else:
            used |= set(b)
        kind = "X" if b[0] < 8 else "A"
        load[tuple(b)] = load.get(tuple(b), 0.0) + t
        out[n] = {"kind": kind, "cpus": b, "width": len(b), "preferred": f"{k}{w}", "preferred_ms": round(t, 2),
                  "profiled_ms_at_placement": round(prof(n, kind, len(b)), 2), "how": how}
    return out


def main():
    P = {}
    for fam in ("legged_nav", "legged_vla"):
        S = json.load(open(f"{K}/specs/{fam}.json"))["networks"]
        pl = place(list(S))
        P[fam] = pl
        lines = [f"# {fam} tuned ROS 2 (A6): NODE PERIOD_MS N_INST DEADLINE_MS CPUS BACKEND -- k3ir args"]
        for n, v in S.items():
            c = pl[n]["cpus"]; cs = f"{c[0]}-{c[-1]}" if len(c) > 1 else str(c[0])
            lines.append(f"{n} {v.get('period', 0)} {v.get('num_instances', 1)} {v.get('window_duration', 0)} {cs} "
                         f"{'x100' if pl[n]['kind'] == 'X' else 'a100'} -- {ARGS[n]}")
        open(f"{K}/board/up/cfg/{fam}.tuned", "w").write("\n".join(lines) + "\n")
        print(fam, json.dumps(pl, indent=0))
    json.dump(P, open(f"{K}/results/placement_tuned.json", "w"), indent=1)


if __name__ == "__main__":
    main()
