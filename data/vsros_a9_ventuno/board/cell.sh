#!/bin/bash
# cell.sh FAM ARM BLOCK ORDER NETS : one interleaved block (one fresh XPU-RT run + one ROS 2 run of ARM), ORDER xr|rx
D=/home/arduino/vq/vsros/a9; FAM=$1; ARM=$2; I=$3; ORD=$4; NETS=$5; R=$D/results/$FAM; mkdir -p $R
WK=walk.sh; [ $FAM = legged_nav ] && { WK=walkq.sh; export WALKER=k3ir_q ROSBIN=ros_a9q; }
x() { bash $D/board/$WK $R $D/walker/$FAM.models $D/walker/$FAM.table ${ARM}_xpurt_r$I | sed "s/^/XPURT $FAM $ARM r$I /"; }
r() { P=rosd; [ $ARM = tuned ] && P=rost; MF=$D/ros/models.txt; [ -f $D/ros/models_$FAM.txt ] && MF=$D/ros/models_$FAM.txt; [ -f $D/ros/models_${FAM}_$ARM.txt ] && MF=$D/ros/models_${FAM}_$ARM.txt; bash $D/ros/run.sh $MF "$NETS" $R/${ARM}_${P}_r$I.csv > $R/${ARM}_${P}_r$I.stdout 2>&1;
      echo "ROS $FAM $ARM r$I $(grep -E 'ROS_RC' $R/${ARM}_${P}_r$I.stdout) $(grep -c DELIVERY $R/${ARM}_${P}_r$I.stdout) $(grep -E 'MB_VERIFY' $R/${ARM}_${P}_r$I.stdout | tr '\n' ' ' | cut -c1-200)"; }
if [ $ORD = xr ]; then x; r; else r; x; fi
docker ps -q | head -3
