#!/bin/bash
# PREDECLARE A23 on K1, after the main A16 queue: per config (full, hetero, quad), CP-SAT warm-best plans at the declared
# wl period and at A14's x k period (feasibility record: planned periodic misses), then the A23 period (1.25 x L224),
# static builds and one rotated session {static, static+lanes(n/a), default ROS 2, tuned ROS 2}.
cd /scratch2/dima/vsros_sweep/k1
P=/scratch2/dima/k3_rt/venv/bin/python
# (run by arb_campaign.sh after the other remaining cells)
# A24: depth_contended contains yolov8_nano_sc -> per-channel yolov8 (k1a24 trees); fastdepth / dronet_sf per-tensor.
export PFX=k1a24 STAGE=k1_a24 GEN=gen_k1c_a24 TUNED=tuned_a24 DEPTH_OK=1
until [ -f /scratch2/dima/vsros_sweep/k1/A24_READY ]; do sleep 120; done
R=results/depth_contended_feasibility.txt; echo "# A23 feasibility record (planned periodic misses of the CP-SAT warm-best plan) $(date -Is)" >> $R
for g in full hetero quad; do
  c=k1a24_depth_contended_$g; S=xpurt/data/toplevel/vsros_k1/networks_$c.json; B=bins/$c
  for mode in wl k a23; do
    $P scripts/set_depth_periods.py $S $mode
    rm -f $B/sched_${c}_cpsat.json $B/cpsat_status.txt
    if [ $mode = a23 ]; then STATIC=1 KEEP_BUILD=1 scripts/build_cpsat.sh depth_contended $g || { echo "$c A23 CPSAT_FAILED"; continue 2; }
    else STATIC=1 scripts/build_cpsat.sh depth_contended $g > /dev/null; fi
    m=$(grep -oE "cpsat: makespan=[0-9.]+ ms .*periodic window misses=[0-9]+" logs/build/${c}_cpsat.log | tail -1 | grep -oE "misses=[0-9]+")
    fb=$(grep -q "FALLBACK to the hint" logs/build/${c}_cpsat.log && echo " (hint fallback)")
    echo "$c $mode $(grep -m1 -oE 'fastdepth:[0-9.]+x[0-9]+' <<< "$($P -c "import json;d=json.load(open('$S'))['networks'];print('fastdepth:%sx%s'%(d['fastdepth']['period'],d['fastdepth']['num_instances']))")") planned_${m:-misses=NA}$fb" | tee -a $R
    [ $mode != a23 ] && cp logs/build/${c}_cpsat.log logs/build/${c}_cpsat_$mode.log
  done
  scripts/arb_session.sh depth_contended $g || echo "$c SESSION_FAILED"   # arbiter era
  rm -rf modelblaster/build/k1_xpurt_cp/_build/sched_${c}_cpsat
done
echo DEPTH_A23_DONE
