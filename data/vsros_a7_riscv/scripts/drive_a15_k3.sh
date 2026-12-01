#!/bin/bash
# PREDECLARE A15 on the K3 families: the vendor arm with the A15 selection (only mlp_control_sd changed: EP fp16 -> fp32,
# A13a) rerun in the cells containing a changed network, paired with 5 fresh runs of the same primary XPU-RT arm
# (bin_xpcp, unchanged), runblock.py as A7 -> results/k3/<cell>_a15/summary.json
export PATH=/usr/local/bin:/usr/bin:/bin
A7=/scratch2/dima/vsros_sweep/a7_riscv; K3=/scratch2/dima/vsros_sweep/k3; PY=/scratch2/dima/k3_rt/venv/bin/python
export XF_RESULTS=$A7/results/k3 XF_RRUN=run_a15
cd $A7
for fam in ${FAMS:-control_mix perception_heavy tight_loop_hot}; do
  cell=${fam}_full
  [ -f results/k3/${cell}_a15/summary.json ] && { echo "[$cell] a15 done"; continue; }
  echo "=== [$cell] A15 $(date -Is)"
  $PY scripts/mkplan_k3.py results/sel_k3_selection_a15.json $cell
  $PY - $cell <<'P'
import json, sys
c = sys.argv[1]; p = f"/scratch2/dima/vsros_sweep/a7_riscv/k3/{c}/plan_a7.json"; d = json.load(open(p)); d["point"] = f"{c}_a15"
json.dump(d, open(p.replace("plan_a7", "plan_a15"), "w"), indent=1)
P
  cp k3/$cell/ros_cfg_a7.txt k3/$cell/ros_cfg_a15.txt
  $PY $K3/scripts/runblock.py --plan k3/$cell/plan_a15.json --reps 5 2>&1 | grep -v "^guard:" | tail -6
  $PY $K3/scripts/analyze.py results/k3/${cell}_a15 $K3/specs/$cell.json
done
echo "=== a15 k3 done $(date -Is)"
