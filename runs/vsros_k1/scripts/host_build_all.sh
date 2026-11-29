#!/bin/bash
# Host-side build (solve + walker + ROS objects) of every cell given as fam:cfg args.
for c in "$@"; do SKIP_ROS_LINK=1 /scratch2/dima/vsros_sweep/k1/scripts/build_cell.sh ${c%%:*} ${c##*:}; done
echo HOST_BUILD_DONE
