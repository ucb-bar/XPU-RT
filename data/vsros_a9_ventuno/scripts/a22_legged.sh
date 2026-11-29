#!/bin/bash
# A22: legged_nav XPU-RT: q8 ViPlanner + DA-V2 on H (walker k3ir_a20 / htp_q8), CLIPSeg on the A78C kinds only;
# arena limit in CP-SAT (XPURT_ARENA_LIMIT=HTP:2:...). Re-profile H, merge, gen, solve.
A=/scratch2/dima/vsros_sweep/a9_ventuno; P=/scratch2/dima/k3_rt/venv/bin/python; cd $A
WK=k3ir_a20 HD=htp_q8 BATCHES="b7 viplanner,da2_depth H=1" scripts/profile_periodic_x.sh
[ -f profile/periodic/b7/profile.json ] || { echo "A22 profile failed"; exit 1; }
$P - <<'EOP'
import json
A = "/scratch2/dima/vsros_sweep/a9_ventuno"
for f in ("profile_a12.json", "profile_a12_xpurt.json"):
    P = json.load(open(f"{A}/profile/{f}"))
    for n, v in json.load(open(f"{A}/profile/periodic/b7/profile.json")).items():
        P[n].setdefault("H_a12_superseded", P[n].get("H")); P[n]["H"] = v["H"]
    if f.endswith("xpurt.json"):
        P["clipseg"].pop("H", None); P["clipseg"].pop("L", None)       # A22: CLIPSeg on the A78C kinds only
    json.dump(P, open(f"{A}/profile/{f}", "w"), indent=1)
    print(f, {n: {k: {w: round(sum(t), 2) for w, t in d.items()} for k, d in P[n].items() if k in "BLH"} for n in ("viplanner", "da2_depth", "clipseg")})
EOP
export VQ_A9=1; for n in viplanner da2_depth clipseg; do rm -rf gen_a12/vmfb/$n gen_a12/profile/*/qcs8275/$n; done
$P modelblaster/harness_k3ir/vq_tools.py gen profile/profile_a12_xpurt.json --out gen_a12
XPURT_ARENA_LIMIT="HTP:2:viplanner,da2_depth,clipseg" scripts/solve.sh legged_nav
grep -E "arena limit|window misses" solve/legged_nav/solve.log | tail -2
echo A22_READY
