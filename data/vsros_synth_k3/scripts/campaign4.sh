#!/bin/bash
# campaign4.sh (Amendment A5): 5 blocks per family of one default-ROS 2 run and one fresh CP-SAT warm-best walker run,
# order alternating (odd blocks ROS 2 first). Lost runs repeated once at the end.
K=/scratch2/dima/vsros_sweep/k3_synth; cd $K
failed=""
for b in 1 2 3 4 5; do
  for fam in legged_nav legged_vla; do
    if [ $((b % 2)) = 1 ]; then arms="ros cpsat"; else arms="cpsat ros"; fi
    for a in $arms; do
      if [ $a = ros ]; then n=d_${fam}_ros_$b; else n=d_${fam}_cpsat_$b; fi
      scripts/runone4.sh $n $a $fam || failed="$failed $n:$a:$fam"
    done
  done
done
for x in $failed; do IFS=: read n a f <<< "$x"; echo "repeat $n"; mv work/board/$n work/board/${n}_lost 2>/dev/null; scripts/runone4.sh $n $a $f; done
echo CAMPAIGN4_DONE failed="$failed"
