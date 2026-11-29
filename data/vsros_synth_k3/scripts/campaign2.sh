#!/bin/bash
# campaign.sh: 5 blocks per family; a block = one run of each arm, arm order alternating between blocks
# (odd blocks ROS 2 first, even blocks XPU-RT first). A run lost to infrastructure is repeated once at the end.
while pgrep -f "runone.sh r_" > /dev/null; do sleep 5; done
K=/scratch2/dima/vsros_sweep/k3_synth; cd $K
failed=""
for b in 1 2 3 4 5; do
  for fam in legged_nav legged_vla; do
    if [ $((b % 2)) = 1 ]; then arms="ros xpurt"; else arms="xpurt ros"; fi
    for a in $arms; do scripts/runone2.sh r_${fam}_${a}_$b || failed="$failed r_${fam}_${a}_$b"; done
  done
done
for n in $failed; do echo "repeat $n"; mv work/board/$n work/board/${n}_lost 2>/dev/null; scripts/runone2.sh $n; done
echo CAMPAIGN_DONE failed="$failed"
