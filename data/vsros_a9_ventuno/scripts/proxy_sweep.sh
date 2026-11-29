#!/bin/bash
# A12 / A12b: HTP proxy + CPU-fallback placement, chosen by in-walker H latency (25 back-to-back jobs, 5 warm, median)
A=/scratch2/dima/vsros_sweep/a9_ventuno; P=/scratch2/dima/k3_rt/venv/bin/python; export PATH=/usr/local/bin:/usr/bin:/bin VQ_A9=1
SSHO="-o BatchMode=yes -p 22624 -i $HOME/.ssh/ventuno_q"; D=/home/arduino/vq/vsros/a9; W=$A/profile/proxy; mkdir -p $W
NETS="yolov8_nano dronet fastdepth mlp_control_sf yolov8_nano_sh"
$P -c "import sys;sys.path.insert(0,'$A/scripts');import mk_a9 as m;m.mk_models('proxy',nets='$NETS'.split())"
mv $A/walker/proxy.models $W/models.txt; mv $A/walker/proxy.groups.json $W/groups.json
NODES=$(echo $NETS | tr ' ' '\n' | awk '{printf "%s%s=%s", (NR>1?",":""), $1, $1}')
TABS=$($P $A/modelblaster/harness_k3ir/vq_tools.py proftables $W/groups.json --nodes $NODES --widths H=1 --epochs 25 --warm 5 --outdir $W/tables)
echo "$TABS" > $W/tables.list
ssh $SSHO arduino@127.0.0.1 "mkdir -p $D/profile/proxy"; rsync -a -e "ssh $SSHO" $W/ arduino@127.0.0.1:$D/profile/proxy/
BT=$(echo $TABS | sed "s#tables/#$D/profile/proxy/tables/#g")
for cfg in ${CFGS:-p7_inl p3_inl p7_f3 p6_f2 p3_f2 p2_f3}; do
  pc=${cfg#p}; pc=${pc%%_*}; f=${cfg#*_}; fb=-1; [ $f != inl ] && fb=${f#f}
  /scratch/dima/ventuno/scripts/vq_lock.sh a9_proxy_$cfg "WALKER=k3ir_a12 PROXY=16:$pc bash $D/board/walkq.sh $D/profile/proxy models.txt $BT tr_$cfg --htp-fb-cpu $fb"
  rsync -a -e "ssh $SSHO" arduino@127.0.0.1:$D/profile/proxy/ $W/
  $P $A/modelblaster/harness_k3ir/vq_tools.py profparse $(echo $TABS | sed "s#tables/#$W/tables/#g") $W/tr_$cfg --out $W/prof_$cfg.json && \
    $P -c "import json;d=json.load(open('$W/prof_$cfg.json'));print('$cfg', {n:round(sum(v['H']['1']),3) for n,v in d.items()})"
done
