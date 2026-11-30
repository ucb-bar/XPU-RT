#!/bin/bash
# A10 K1 `full`: per family, CP-SAT warm-best solve + walker (host, solve lock), then under the K1 board lock:
# default ROS 2 (A5), tuned ROS 2 (A6), hand-pinned (A3 rule, sensitivity), each 5 runs interleaved with 5 fresh
# XPU-RT `full` runs.
cd /scratch2/dima/vsros_sweep/k1
for f in 3net control_mix depth_contended perception_heavy saturation scale_ladder tight_loop_hot bimodal; do
  c=k1v_${f}_full
  KEEP_BUILD=1 scripts/build_cpsat.sh $f full || { echo "$c CPSAT_FAILED"; continue; }
  flock /scratch2/dima/vsros_sweep/.k1_board bash -c "
    scripts/link_ros_from_cpsat.sh $f full && ARMS='cpsat rosdef' scripts/run_cell.sh $f full
    scripts/build_tuned.sh $f full && ARMS='cpsat rostuned' scripts/run_cell.sh $f full
    scripts/link_ros_from_cpsat.sh $f full && ARMS='cpsat ros' scripts/run_cell.sh $f full" || echo "$c BOARD_PHASE_FAILED"
done
echo FULL_DONE
