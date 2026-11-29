#!/bin/bash
# A9 legged_nav, H kind after Q277: viplanner@H = the QAIRT W8A8 context (vipl_mul_w8a8h1.25mix.bin, vendor-kernel unit),
# da2_depth@H / clipseg@H = our htp in lane-share mode (the run configuration); walker k3ir_q (QNN-capable build).
A=/scratch2/dima/vsros_sweep/a9_ventuno; P=/scratch2/dima/k3_rt/venv/bin/python; export PATH=/usr/local/bin:/usr/bin:/bin VQ_A9=1
SSHO="-o BatchMode=yes -p 22624 -i $HOME/.ssh/ventuno_q"; D=/home/arduino/vq/vsros/a9; W=$A/profile/leggedH; rm -rf $W; mkdir -p $W
cp $A/walker/legged_nav.models $W/models.txt; cp $A/walker/legged_nav.groups.json $W/groups.json
TABS=$($P $A/modelblaster/harness_k3ir/vq_tools.py proftables $W/groups.json --nodes viplanner=viplanner,da2_depth=da2_depth,clipseg=clipseg --widths H=1 --epochs 12 --warm 2 --outdir $W/tables)
ssh $SSHO arduino@127.0.0.1 "mkdir -p $D/profile/leggedH"; rsync -a -e "ssh $SSHO" $W/ arduino@127.0.0.1:$D/profile/leggedH/
BT=$(echo $TABS | sed "s#tables/#$D/profile/leggedH/tables/#g")
/scratch/dima/ventuno/scripts/vq_lock.sh a9_prof_leggedH "WALKER=k3ir_q bash $D/board/walkq.sh $D/profile/leggedH models.txt $BT tr"
rsync -a -e "ssh $SSHO" arduino@127.0.0.1:$D/profile/leggedH/ $W/; cp /scratch/dima/ventuno/logs/a9_prof_leggedH.log $W/; cat $W/a9_prof_leggedH.log
$P $A/modelblaster/harness_k3ir/vq_tools.py profparse $(echo $TABS | sed "s#tables/#$W/tables/#g") $W/tr --out $W/profile.json && cat $W/profile.json
