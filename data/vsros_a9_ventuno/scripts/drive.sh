#!/bin/bash
# wait for each cell's solve (solve.sh writes walker/FAM.table), then run its campaign
A=/scratch2/dima/vsros_sweep/a9_ventuno
for f in ${FAMS:-3net control_mix depth_contended perception_heavy saturation scale_ladder tight_loop_hot legged_nav}; do
  until [ -f $A/walker/$f.table ] || grep -q "\[$f\] no schedule" $A/logs/solve*.out 2>/dev/null; do sleep 20; done
  [ -f $A/walker/$f.table ] || { echo "[$f] skipped: no schedule"; continue; }
  echo "=== $f $(date -Is)"; $A/scripts/campaign.sh $f
done
echo DRIVE_DONE
