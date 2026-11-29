#!/bin/bash
# parm.sh FAM ARM I : one arm run of the A12 paired session (nets / flags from results_a12/FAM/*.txt on the board)
D=/home/arduino/vq/vsros/a9; FAM=$1; a=$2; i=$3; O=$D/results_a12/$FAM; cd $O
MF=$D/ros/models.txt; [ -f $D/ros/models_$FAM.txt ] && MF=$D/ros/models_$FAM.txt
MT=$MF; [ -f $D/ros/models_${FAM}_tuned.txt ] && MT=$D/ros/models_${FAM}_tuned.txt
WK=k3ir_a12; HD=htp; RB=ros_a9q
RUN=run.sh
[ $FAM = legged_nav ] && { WK=k3ir_a20; HD=htp_q8; RB=ros_a9q8; RUN=run_multi.sh; }   # S2: one ROS 2 process per node    # A20: our static W8A8 ViPlanner (q8 htp tree)
case $a in
  x9)  WALKER=$WK HTPDIR=$HD PROXY=16:2 bash $D/board/walkq.sh $O $D/walker/$FAM.models $D/walker/$FAM.warm,$D/walker/$FAM.table x9_r$i ;;
  rd)  ROSBIN=$RB HTPDIR=$HD bash $D/ros/$RUN $MF "$(cat nets_default.txt)" $O/rd_r$i.csv > $O/rd_r$i.stdout 2>&1; grep -E "ROS_RC" $O/rd_r$i.stdout ;;
  rt)  ROSBIN=$RB HTPDIR=$HD bash $D/ros/$RUN $MT "$(cat nets_tuned.txt)" $O/rt_r$i.csv > $O/rt_r$i.stdout 2>&1; grep -E "ROS_RC" $O/rt_r$i.stdout ;;
  r7)  bash /home/arduino/vq/vsros/a7/rt/ros_run_rt.sh "$(cat nets_a7.txt)" $O/r7_r$i.csv > $O/r7_r$i.stdout 2>&1; grep -E "ROS_RC" $O/r7_r$i.stdout ;;
  x10) TMO=$(cat tmo.txt) bash $D/board/a10walk.sh $O $D/a10x/cells/$FAM/models.txt $D/a10x/cells/$FAM/warm.txt,$D/a10x/cells/$FAM/table.txt x10_r$i $(cat a10_flags.txt) --qnn-poll-us 9999 ;;
esac
