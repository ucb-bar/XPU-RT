#!/bin/bash
# Remaining K1 A16 cells after the switch to Sam's arbiter (2026-11-29 ~18:30): solve + static builds on garden, then one
# arbiter session per cell (arb_session.sh); depth_contended under A23 last (depth_a23.sh, also arbiter-based).
cd /scratch2/dima/vsros_sweep/k1
export PFX=k1a8 STAGE=k1_a8 GEN=gen_k1c_a8 TUNED=tuned_a8
# yolov8 cells (control_mix, perception_heavy, saturation quad; bimodal quad, full) held: per-tensor vs per-channel int8 undecided (Dima)
for x in scale_ladder:quad tight_loop_hot:quad; do
  f=${x%%:*}; g=${x##*:}; c=k1a8_${f}_$g
  W=3600; [ $f = bimodal ] && W=10800   # bimodal: 31.9k ops; the 3600 s wall (infra) timed out in plot/post-processing
  CPSAT_WALL=$W STATIC=1 KEEP_BUILD=1 scripts/build_cpsat.sh $f $g || { echo "$c CPSAT_FAILED"; continue; }
  scripts/arb_session.sh $f $g || echo "$c SESSION_FAILED"
  rm -rf modelblaster/build/k1_xpurt_cp/_build/sched_${c}_cpsat
done
# depth_contended waits for the A25 fastdepth mixed kernels + re-profile (not run here)
echo ARB_CAMPAIGN_DONE
