#!/bin/bash
# Q366: rerun k1a8_depth_contended_full under the 1.25 x L224 period rule, after campaign_a8b.sh has finished.
cd /scratch2/dima/vsros_sweep/k1
until grep -q A8_DONE logs/campaign_a8.out; do sleep 120; done
export PFX=k1a8 STAGE=k1_a8 GEN=gen_k1c_a8 TUNED=tuned_a8
S=xpurt/data/toplevel/vsros_k1/networks_k1a8_depth_contended_full.json
cp $S.unscaled $S
rm -f bins/k1a8_depth_contended_full/sched_k1a8_depth_contended_full_cpsat.json bins/k1a8_depth_contended_full/cpsat_status.txt
STATIC=1 KEEP_BUILD=1 scripts/build_cpsat.sh depth_contended full
r=$(/scratch2/dima/k3_rt/venv/bin/python scripts/depth_feasibility.py k1a8_depth_contended_full logs/build/k1a8_depth_contended_full_cpsat.log $S); echo "$r"
if echo "$r" | grep -q RESCALED; then rm -f bins/k1a8_depth_contended_full/sched_k1a8_depth_contended_full_cpsat.json bins/k1a8_depth_contended_full/cpsat_status.txt; STATIC=1 KEEP_BUILD=1 scripts/build_cpsat.sh depth_contended full; fi
flock /scratch2/dima/vsros_sweep/.k1_board bash -c "scripts/link_ros_from_cpsat.sh depth_contended full && scripts/build_tuned.sh depth_contended full && scripts/run_session.sh depth_contended full"
rm -rf modelblaster/build/k1_xpurt_cp/_build/sched_k1a8_depth_contended_full_cpsat
echo DEPTH_FULL_RERUN_DONE
