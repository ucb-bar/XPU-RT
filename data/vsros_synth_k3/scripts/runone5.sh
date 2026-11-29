#!/bin/bash
# runone5.sh NAME ARM FAM : Amendment A6 runs. ARM ros (tuned ROS 2, run_ros_tuned.sh) | cpsat (walker on tabs/x_cpsat_FAM.txt)
source /scratch2/dima/vsros_sweep/k3_synth/scripts/sshopts.sh
K=/scratch2/dima/vsros_sweep/k3_synth; cd $K
n=$1; arm=$2; fam=$3
[ -f work/board/$n/DONE ] && { echo "$n done already"; exit 0; }
if [ $arm = ros ]; then cmd="bash run_ros_tuned.sh $fam $n"; else cmd="bash run_x.sh cpsat_$fam $n"; fi
scripts/k3lockq.sh $n "$cmd"; rc=$?
mkdir -p work/board/$n
if [ $arm = ros ]; then
  rsync -a -e "ssh $SSHO" --exclude roslog root@10.0.3.2:/root/dima_k3_vsros_synth/out/$n/ work/board/$n/
else
  rsync -a -e "ssh $SSHO" "root@10.0.3.2:/root/dima_k3_vsros_synth/out/$n.*" root@10.0.3.2:/root/dima_k3_vsros_synth/logs/$n.out work/board/$n/
fi
cp logs/$n.log work/board/$n/hold.log
[ $rc = 0 ] && touch work/board/$n/DONE
echo "$n rc=$rc"; exit $rc
