#!/bin/bash
# PREDECLARE A24 on K1: per-channel int8 yolov8 (A21 IRs, ModelBlaster a21-islands-k1 = vsros-k1 a3aa4e56) in every
# yolov8 cell. Trees: build/k1_a24 (k1_a8 + per-channel yolov8), xpurt/gen_k1c_a24, tuned_a24; cells k1a24_*.
#  1. width-1 yolov8 profiles: the A21 variant profiles (a21_prof.sh, same IR + code) copied in; dispatch graphs emitted
#  2. width-2/4 yolov8 profiles through the arbiter (arb_prof_widths.sh)
#  3. specs; cells full -> hetero -> quad: CP-SAT warm-best + static builds, arbiter session (static, lanes, default,
#     tuned); depth_contended through depth_a23.sh (A23) once A24_READY exists.
cd /scratch2/dima/vsros_sweep/k1
source env.sh
export PFX=k1a24 STAGE=k1_a24 GEN=gen_k1c_a24 TUNED=tuned_a24
# A25: cells run the A17-passing variant; for now only the int8 per-channel nano/_sc cells run (3net, control_mix);
# cells with _se/_sf/_sh (mixed) or fastdepth (mixed) wait for the curated rvv_f16 kernels + the mixed re-profile.
Y="yolov8_nano yolov8_nano_sc"
until grep -q A21_PROF_DONE logs/a21_prof.out 2>/dev/null; do sleep 120; done
for m in yolov8_nano yolov8_nano_sc; do for c in c0 c1; do ls xpurt/gen_k1c_a21/profile/rvv_x60_${c}_int8/spacemit_x60/$m/*/*/topo_[04]/results.csv > /dev/null 2>&1 || { echo "A24 missing A21 w1 profile $m $c: stop"; exit 1; }; done; done
for m in $Y; do
  (cd $MB_ROOT && $PY -m modelblaster.pipeline.emit_dispatch_graph --ir build/k1_a24/$m/int8/graph.json --out-root $XPURT_ROOT/gen_k1c_a24/vmfb --target spacemit_x60 --hw rvv_x60 > /dev/null)
  for c in c0 c1; do
    s=$(ls -d xpurt/gen_k1c_a21/profile/rvv_x60_${c}_int8/spacemit_x60/$m 2>/dev/null)
    [ -n "$s" ] || { echo "A24 missing A21 w1 profile $m $c"; continue; }
    mkdir -p xpurt/gen_k1c_a24/profile/rvv_x60_$c/spacemit_x60; cp -r $s xpurt/gen_k1c_a24/profile/rvv_x60_$c/spacemit_x60/
    for d in $(find xpurt/gen_k1c_a24/profile/rvv_x60_c1/spacemit_x60/$m -type d -name topo_4 2>/dev/null); do mv $d $(dirname $d)/topo_0; done
  done
done
echo "=== A24 widths $(date -Is)"
MODELS="$Y" scripts/arb_prof_widths.sh
FAMS=3net,control_mix $PY scripts/mk_specs_k1_a1.py
for g in full hetero quad; do for f in 3net control_mix; do
  c=k1a24_${f}_$g; W=3600; [ $f = bimodal ] && W=10800
  CPSAT_WALL=$W STATIC=1 KEEP_BUILD=1 scripts/build_cpsat.sh $f $g || { echo "$c CPSAT_FAILED"; continue; }
  scripts/arb_session.sh $f $g || echo "$c SESSION_FAILED"
  rm -rf modelblaster/build/k1_xpurt_cp/_build/sched_${c}_cpsat
done; done
echo A24_CAMPAIGN_DONE
