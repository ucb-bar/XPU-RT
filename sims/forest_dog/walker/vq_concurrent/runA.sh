#!/bin/bash
# host: measurement A: one arbiter job per walker run (tables tabs/ev/<arm>_<tag>.table, models tabs/<rung>[ns].models)
W=${XPURT_STUDY_ROOT:-$HOME/xpurt_studies}/vq_concurrent; cd $W
for spec in "$@"; do   # spec = ARM:TAG (ARM x|b), e.g. x:R0_single
  a=${spec%%:*}; tag=${spec#*:}; rung=${tag%%_*}
  px=16:7; [ $a = b ] && px=16:7,17:6,19:5,20:4,21:3,22:2
  N=A_${a}_${tag}
  [ -f out/runs/$N.0.csv ] && { echo "skip $N"; continue; }
  VQ_TIMEOUT=420 scripts/arbx.sh $N bash $W/scripts/j_walk.sh $N $rung.models tabs/ev/${a}_${tag}.table $px 2>&1 | tail -1
  grep -E '^RESULT|rror|WATCHDOG|refus' logs/$N.log | head -3
done
