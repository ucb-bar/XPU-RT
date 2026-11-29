#!/bin/bash
# A9 VENTUNO solver/A6 inputs (not results), second pass: (a) A55 x4 (CPUs 4-7) for the A6 tuned rule of the 17 sweep
# networks (not offered to XPU-RT: CPU 7 is the proxy), (b) the legged_nav networks on every kind (8 jobs, 2 warm).
A=/scratch2/dima/vsros_sweep/a9_ventuno; P=/scratch2/dima/k3_rt/venv/bin/python; export PATH=/usr/local/bin:/usr/bin:/bin VQ_A9=1
SSHO="-o BatchMode=yes -p 22624 -i $HOME/.ssh/ventuno_q"; D=/home/arduino/vq/vsros/a9
run() {  # NAME MODELS GROUPS NODES WIDTHS EPOCHS WARM
  W=$A/profile/$1; rm -rf $W; mkdir -p $W; cp $2 $W/models.txt; cp $3 $W/groups.json
  TABS=$($P $A/modelblaster/harness_k3ir/vq_tools.py proftables $W/groups.json --nodes $4 --widths $5 --epochs $6 --warm $7 --outdir $W/tables | tr ',' '\n' | grep -v "prof_loco_H" | paste -sd,)
  ssh $SSHO arduino@127.0.0.1 "mkdir -p $D/profile/$1"; rsync -a -e "ssh $SSHO" $W/ arduino@127.0.0.1:$D/profile/$1/
  BT=$(echo $TABS | sed "s#tables/#$D/profile/$1/tables/#g")
  /scratch/dima/ventuno/scripts/vq_lock.sh a9_prof_$1 "bash $D/board/walk.sh $D/profile/$1 models.txt $BT tr"
  rsync -a -e "ssh $SSHO" arduino@127.0.0.1:$D/profile/$1/ $W/; cp /scratch/dima/ventuno/logs/a9_prof_$1.log $W/
  $P $A/modelblaster/harness_k3ir/vq_tools.py profparse $(echo $TABS | sed "s#tables/#$W/tables/#g") $W/tr --out $W/profile.json && echo "$1 profiled"
}
for b in ${L4B:-1 2 3}; do
  NODES=$($P -c "import json;print(','.join(f'{k}={k}' for k in json.load(open('$A/profile/b$b/groups.json')) if '@' not in k))")
  run l4_b$b $A/profile/b$b/models.txt $A/profile/b$b/groups.json $NODES L=4 25 5
done
run legged $A/walker/legged_nav.models $A/walker/legged_nav.groups.json loco=loco,viplanner=viplanner,da2_depth=da2_depth,clipseg=clipseg B=1+2+4,L=1+2+4,H=1 8 2
$P - <<'EOP'
import json, glob
A = "/scratch2/dima/vsros_sweep/a9_ventuno"
P = json.load(open(f"{A}/profile/profile.json"))
for f in sorted(glob.glob(f"{A}/profile/l4_b*/profile.json")) + [f"{A}/profile/legged/profile.json"]:
    for n, k in json.load(open(f)).items():
        for kk, vv in k.items():
            P.setdefault(n, {}).setdefault(kk, {}).update(vv)
json.dump(P, open(f"{A}/profile/profile.json", "w"), indent=1)
for n in ("loco", "viplanner", "da2_depth", "clipseg"):
    print(n, {kk: {w: round(sum(v), 2) for w, v in vv.items()} for kk, vv in P.get(n, {}).items()})
EOP
