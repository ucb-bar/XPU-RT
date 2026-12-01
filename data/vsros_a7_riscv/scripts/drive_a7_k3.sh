#!/bin/bash
# PREDECLARE A7 on the K3 families: ROS 2 + best existing runtime (harness ros2_ort, per-network selection) vs the
# primary XPU-RT arm (CP-SAT warm-best, unchanged bin_xpcp), 5 + 5 interleaved runs per cell, runblock.py (both locks,
# idle gate, < 280 s holds, FIFO only for the walker via k3_rt_run.sh) -> a7_riscv/results/k3/<cell>_a7/summary.json
export PATH=/usr/local/bin:/usr/bin:/bin
A7=/scratch2/dima/vsros_sweep/a7_riscv; K3=/scratch2/dima/vsros_sweep/k3; PY=/scratch2/dima/k3_rt/venv/bin/python
export XF_RESULTS=$A7/results/k3 XF_RRUN=run_a7
cd $A7
for fam in ${FAMS:-3net bimodal control_mix depth_contended perception_heavy saturation scale_ladder tight_loop_hot}; do
  cell=${fam}_full
  [ -f results/k3/${cell}_a7/summary.json ] && { echo "[$cell] a7 done"; continue; }
  echo "=== [$cell] A7 $(date -Is)"
  $PY scripts/mkplan_k3.py results/sel_k3_selection.json $cell
  $PY $K3/scripts/runblock.py --plan k3/$cell/plan_a7.json --reps ${REPS:-5} 2>&1 | grep -v "^guard:" | tail -6
  $PY $K3/scripts/analyze.py results/k3/${cell}_a7 $K3/specs/$cell.json
done
echo "=== a7 k3 done $(date -Is)"
