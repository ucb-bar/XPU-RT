#!/bin/bash
# A6 queue: wait for A5, width-2/4 profiles, then per cell tuned build + 5 x (CP-SAT warm-best + tuned ROS 2).
cd /scratch2/dima/vsros_sweep/k1
until grep -q A5_DONE logs/campaign_a5.out; do sleep 30; done
scripts/profile_widths.sh > logs/prof_widths.out 2>&1
for f in 3net control_mix depth_contended perception_heavy saturation scale_ladder tight_loop_hot bimodal; do for g in hetero quad; do
  scripts/build_tuned.sh $f $g || { echo "$f:$g TUNED_BUILD_FAILED"; continue; }
  ARMS="cpsat rostuned" scripts/run_cell.sh $f $g || echo "$f:$g RUN_FAILED"
done; done
echo A6_DONE
