#!/bin/bash
# A9 VENTUNO campaign for one cell: 5 blocks default (A5) + 5 blocks tuned (A6), each block = one fresh XPU-RT run +
# one ROS 2 run, arm order alternating between blocks; one vq_lock hold per block. Infrastructure failures are retried
# once at the end (PREDECLARE runs rule).
A=/scratch2/dima/vsros_sweep/a9_ventuno; P=/scratch2/dima/k3_rt/venv/bin/python; export PATH=/usr/local/bin:/usr/bin:/bin
FAM=$1; R="ssh -o BatchMode=yes -p 22624 -i $HOME/.ssh/ventuno_q"; D=/home/arduino/vq/vsros/a9
TUN=$($P $A/scripts/mk_a9.py tuned $FAM); DEF=$($P $A/scripts/mk_a9.py default $FAM)
for d in walker ros board specs; do rsync -a -e "$R" $A/$d/ arduino@127.0.0.1:$D/$d/; done
mkdir -p $A/results/$FAM; echo "$TUN" > $A/results/$FAM/nets_tuned.txt; echo "$DEF" > $A/results/$FAM/nets_default.txt
for ARM in default tuned; do
  NETS=$DEF; [ $ARM = tuned ] && NETS=$TUN
  for i in 1 2 3 4 5; do
    ORD=xr; [ $((i % 2)) = 0 ] && ORD=rx
    /scratch/dima/ventuno/scripts/vq_lock.sh a9_${FAM}_${ARM}_$i "bash $D/board/cell.sh $FAM $ARM $i $ORD $NETS"
    grep -E "^XPURT|^ROS" /scratch/dima/ventuno/logs/a9_${FAM}_${ARM}_$i.log | grep -v HTPMODEL
  done
done
rsync -a -e "$R" arduino@127.0.0.1:$D/results/$FAM/ $A/results/$FAM/
