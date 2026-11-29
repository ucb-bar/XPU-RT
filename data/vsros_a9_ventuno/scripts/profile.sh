#!/bin/bash
# A9 VENTUNO: solver-input profiles (not results): every network on every kind/width through the walker itself
# (k3ir_vqa9 mm, chain tables, 25 back-to-back jobs, first 5 warm), SCHED_FIFO 20, HTP proxy hart 16 on CPU 7.
A=/scratch2/dima/vsros_sweep/a9_ventuno; P=/scratch2/dima/k3_rt/venv/bin/python; export PATH=/usr/local/bin:/usr/bin:/bin VQ_A9=1
SSHO="-o BatchMode=yes -p 22624 -i $HOME/.ssh/ventuno_q"; D=/home/arduino/vq/vsros/a9
B=0
for batch in "mlp_control mlp_control_sa mlp_control_sd mlp_control_sf dronet dronet_sb" "dronet_sc dronet_sd dronet_se dronet_sf dronet_sg fastdepth" "yolov8_nano yolov8_nano_sc yolov8_nano_se yolov8_nano_sf yolov8_nano_sh"; do
  B=$((B+1)); W=$A/profile/b$B; rm -rf $W; mkdir -p $W
  $P -c "
import sys;sys.path.insert(0,'$A/scripts');import mk_a9 as m;m.mk_models('prof_b$B',nets='$batch'.split())"
  mv $A/walker/prof_b$B.models $W/models.txt; mv $A/walker/prof_b$B.groups.json $W/groups.json
  NODES=$(echo $batch | tr ' ' '\n' | awk '{printf "%s%s=%s", (NR>1?",":""), $1, $1}')
  TABS=$($P $A/modelblaster/harness_k3ir/vq_tools.py proftables $W/groups.json --nodes $NODES --widths B=1+2+4,L=1+2,H=1 --epochs 25 --warm 5 --outdir $W/tables)
  echo "$TABS" > $W/tables.list
  ssh $SSHO arduino@127.0.0.1 "mkdir -p $D/profile/b$B"
  rsync -a -e "ssh $SSHO" $W/ arduino@127.0.0.1:$D/profile/b$B/
  BT=$(echo $TABS | sed "s#tables/#$D/profile/b$B/tables/#g")
  /scratch/dima/ventuno/scripts/vq_lock.sh a9_prof_b$B "bash $D/board/walk.sh $D/profile/b$B models.txt $BT tr"
  rsync -a -e "ssh $SSHO" arduino@127.0.0.1:$D/profile/b$B/ $W/
  cp /scratch/dima/ventuno/logs/a9_prof_b$B.log $W/
  TL=$(echo $TABS | sed "s#tables/#$W/tables/#g")
  $P $A/modelblaster/harness_k3ir/vq_tools.py profparse $TL $W/tr --out $W/profile.json && echo "b$B profiled"
done
$P - <<'EOP'
import json, glob
P = {}
for f in sorted(glob.glob("/scratch2/dima/vsros_sweep/a9_ventuno/profile/b*/profile.json")):
    P.update(json.load(open(f)))
json.dump(P, open("/scratch2/dima/vsros_sweep/a9_ventuno/profile/profile.json", "w"), indent=1)
for n, k in P.items(): print(n, {kk: {w: round(sum(v), 3) for w, v in vv.items()} for kk, vv in k.items()})
EOP
