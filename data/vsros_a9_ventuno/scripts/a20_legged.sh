#!/bin/bash
# A20: legged_nav with our static W8A8 ViPlanner: H re-profile (periodic, walker k3ir_a20 / htp_q8), merge, gen, solve, paired rerun
A=/scratch2/dima/vsros_sweep/a9_ventuno; P=/scratch2/dima/k3_rt/venv/bin/python; cd $A
until grep -q "ros_a9q8\|BUILD_OK" logs/build_a20.out 2>/dev/null && grep -q BUILD_OK logs/build_a20.out; do sleep 20; done
WK=k3ir_a20 HD=htp_q8 BATCHES="b7 viplanner,da2_depth,clipseg H=1" scripts/profile_periodic_x.sh
$P - <<'EOP'
import json
A = "/scratch2/dima/vsros_sweep/a9_ventuno"
for f in ("profile_a12.json", "profile_a12_xpurt.json"):
    P = json.load(open(f"{A}/profile/{f}"))
    for n, v in json.load(open(f"{A}/profile/periodic/b7/profile.json")).items():
        P[n].setdefault("H_a12_superseded", P[n].get("H")); P[n]["H"] = v["H"]
    json.dump(P, open(f"{A}/profile/{f}", "w"), indent=1)
EOP
export VQ_A9=1; rm -rf gen_new; $P modelblaster/harness_k3ir/vq_tools.py gen profile/profile_a12_xpurt.json --out gen_new && cp -r gen_new/. gen_a12/ && rm -rf gen_new
mkdir -p results_a12_superseded_qairt_vipl; [ -d results_a12/legged_nav ] && mv results_a12/legged_nav results_a12_superseded_qairt_vipl/
ssh -o BatchMode=yes -p 22624 -i $HOME/.ssh/ventuno_q arduino@127.0.0.1 "mv /home/arduino/vq/vsros/a9/results_a12/legged_nav /home/arduino/vq/vsros/a9/results_a12/legged_nav_superseded_qairt_vipl 2>/dev/null"
scripts/solve.sh legged_nav
echo A20_READY
