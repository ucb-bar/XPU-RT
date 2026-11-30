#!/bin/bash
# phase 2: SCHED_OTHER reference (c1, emu) and isolated-profile walker arms, 3 runs each, interleaved by repetition
cd /scratch2/dima/k3_mmkopt
scripts/sync.sh
scripts/k3lock.sh s4 "bash rounds/s4.sh"; cat logs/s4.log
for r in 1 2 3; do for sr in Ad Bd C2d Ar Br C2r; do
  for a in w_${sr}_iso1 w_${sr}_iso0 r_${sr}_c1 r_${sr}_fixed; do
    [ -f board/up/rounds/${a}_$r.sh ] && scripts/runone.sh ${a}_$r
  done; done; done
echo PHASE2_DONE
