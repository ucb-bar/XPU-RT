#!/bin/bash
# campaign.sh: PLAN.md arms with k3ir_r6 and the re-solved tables, interleaved by repetition (for r, for SR, arms in
# order W-mc, W-int, c1 (A/B only), W-mc old tables); resume-safe
cd /scratch2/dima/k3_kernopt6/memctn
for r in 1 2 3; do for sr in Ad Bd C2d Ar Br C2r; do
  for a in w_${sr}_fmc1 w_${sr}_fint1 r_${sr}_c1 w_${sr}_fmcold1; do
    [ -f up/rounds/${a}_$r.sh ] && scripts/mrun.sh ${a}_$r; done; done; done
echo CAMPAIGN_DONE
