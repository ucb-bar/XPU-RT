#!/bin/bash
# A7 arbiter job: ONE board run, outputs fetched to /scratch2/dima/vsros_sweep/a7_riscv/arb/out/<NAME>/ (tar over $ARBITER_SSH).
#   run1.sh vendor CELL NAME   A7 vendor arm (ros2_ort, vendor ORT / SpaceMIT EP default, SCHED_OTHER, no affinity), cfg from k3a9/
#   run1.sh xpurt  CELL NAME   A9 K3 XPU-RT primary, run in place: /root/dima_k3_vsros_a9/run_x.sh (read-only use, A9 agent's dir)
# No locks (the runner holds them); no deletions on the board.
set -o pipefail
A=/scratch2/dima/vsros_sweep/a7_riscv; R=/root/dima_vsros_a7/k3a9; kind=$1; C=$2; N=$3
mkdir -p $A/arb/out/$N
if [ "$kind" = vendor ]; then
  $ARBITER_SSH "cat > $R/cfg/$C.cfg" < $A/k3a9/$C.cfg
  $ARBITER_SSH "K3RT_ARM_CFG=$R/cfg/$C.cfg K3RT_RUN_PREFIX=$R/run/$N timeout -k 5 90 bash /root/dima_vsros_a7/board/run_ros_a7.sh > $R/run/$N.stdout 2>&1"; rc=$?
  $ARBITER_SSH "cd $R/run && tar cf - $N.*" | tar xf - -C $A/arb/out/$N
else
  # the board table must match the A9 agent's current local table (e.g. bimodal Q399 re-solve); refuse otherwise
  want=$(md5sum /scratch2/dima/vsros_sweep/a9_k3/board/up/tabs/x_$C.txt | cut -c1-32)
  have=$($ARBITER_SSH "md5sum /root/dima_k3_vsros_a9/tabs/x_$C.txt" | cut -c1-32)
  [ "$want" = "$have" ] || { echo "TABLE_MISMATCH $C board $have local $want"; echo "JOBRC $N rc=9"; exit 9; }
  $ARBITER_SSH "cd /root/dima_k3_vsros_a9 && bash run_x.sh $C $N"; rc=$?
  $ARBITER_SSH "cd /root/dima_k3_vsros_a9 && tar cf - out/$N.* logs/$N.out 2>/dev/null" | tar xf - -C $A/arb/out/$N
fi
echo "JOBRC $N rc=$rc"
exit $rc
