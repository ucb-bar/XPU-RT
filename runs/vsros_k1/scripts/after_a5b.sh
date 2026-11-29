#!/bin/bash
# A6 queue (resumed): per cell, under flock /scratch2/dima/vsros_sweep/.k1_board (shared with the A7
# agent), tuned build + 5 x (CP-SAT warm-best + tuned ROS 2). Cells already RUN_DONE are skipped.
cd /scratch2/dima/vsros_sweep/k1
for f in 3net control_mix depth_contended perception_heavy saturation scale_ladder tight_loop_hot bimodal; do for g in hetero quad; do
  c=k1v_${f}_$g
  grep -q "^$c RUN_DONE" logs/campaign_a6.out && continue
  flock /scratch2/dima/vsros_sweep/.k1_board bash -c "scripts/build_tuned.sh $f $g && ARMS='cpsat rostuned' scripts/run_cell.sh $f $g" || echo "$f:$g FAILED"
done; done
echo A6_DONE
