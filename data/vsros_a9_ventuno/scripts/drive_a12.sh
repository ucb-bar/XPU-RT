#!/bin/bash
# A12 paired session driver: one cell at a time (after legged_nav), each once its A10 table exists
A=/scratch2/dima/vsros_sweep/a9_ventuno
while kill -0  2>/dev/null; do sleep 20; done
for f in 3net control_mix depth_contended perception_heavy saturation scale_ladder tight_loop_hot; do
  until [ -f $A/a10x/cells/$f/table.txt ] || grep -q "\[$f A10\] no schedule" $A/logs/solve_a10.out 2>/dev/null; do sleep 20; done
  [ -f $A/a10x/cells/$f/table.txt ] || { echo "[$f] A10 no schedule: skipped"; continue; }
  echo "=== $f $(date -Is)"; $A/scripts/paired.sh $f
done
echo DRIVE_A12_DONE
