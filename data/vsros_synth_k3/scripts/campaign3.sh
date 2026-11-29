#!/bin/bash
# campaign3.sh (Amendment A3 primary arm, CP-SAT warm-best): after the declared-arm campaign, 5 blocks per family of one CP-SAT walker run and one
# fresh ROS 2 run, order alternating (odd blocks ROS 2 first). Lost runs repeated once at the end.
K=/scratch2/dima/vsros_sweep/k3_synth; cd $K
until grep -q CAMPAIGN_DONE logs/campaign2.txt; do sleep 20; done
failed=""
for b in 1 2 3 4 5; do
  for fam in legged_nav legged_vla; do
    if [ $((b % 2)) = 1 ]; then arms="ros cpsat"; else arms="cpsat ros"; fi
    for a in $arms; do
      if [ $a = ros ]; then n=c_${fam}_ros_$b; else n=c_${fam}_cpsat_$b; fi
      scripts/runone3.sh $n $a $fam || failed="$failed $n:$a:$fam"
    done
  done
done
for x in $failed; do IFS=: read n a f <<< "$x"; echo "repeat $n"; mv work/board/$n work/board/${n}_lost 2>/dev/null; scripts/runone3.sh $n $a $f; done
echo CAMPAIGN3_DONE failed="$failed"
