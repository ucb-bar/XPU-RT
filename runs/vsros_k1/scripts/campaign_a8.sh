#!/bin/bash
# K1 reruns under PREDECLARE A8/A11/A13a/A14/A15/A16, after the A10 `full` campaign (old walker) ends:
#  0. install the fp32-aware registry/parser/harness (A13a; weak symbol, int8 behaviour unchanged)
#  1. spot-checks: A8 4-run dronet (spot_board.sh); A11 10+10 mlp_control_sa/_sf; trained mlp_control fp32/fp16/int8
#  2. profiles (w1/2/4) on the A8/A11/A13a/A14 builds of every non-yolov8 network; the yolov8 rungs once the A15 IRs
#     exist (+ A8 4-run spot fixed vs old)
#  3. every family (8) x config (full first, then hetero, quad): A1 spec (PFX=k1a8, GEN=gen_k1c_a8), CP-SAT warm-best
#     re-solve (A3/A4), A14 depth_contended rule, static walker builds (A16: lanes off + lanes on where mlp nets exist),
#     then one rotated 5-block session {static, static+lanes, default ROS 2, tuned ROS 2} under the K1 board lock.
#     Cells with a yolov8 rung are held until the A15 IRs are profiled; the others go first.
cd /scratch2/dima/vsros_sweep/k1
P=/scratch2/dima/k3_rt/venv/bin/python; LK="flock /scratch2/dima/vsros_sweep/.k1_board"
Y=/scratch2/dima/vsros_sweep/a15_chunkfix/build/k1
until grep -q FULL_DONE logs/campaign_full.out; do sleep 60; done
for f in ros/ros2_k1_vs.cpp ros/ros2_k1_vs_next.cpp scripts/mk_ros_registry.py scripts/parse_run.py; do
  [ -f $f.pending ] && { cp $f ${f%.*}_preA13a.${f##*.}; mv $f.pending $f; echo "installed $f"; }; done
echo "=== spot $(date -Is)"
NETS="dronet" A8_GO=1 /scratch2/dima/vsros_sweep/a8_recal/scripts/spot_board.sh k1
$LK timeout 60 ssh k1 "rm -rf /root/dima_a8_k1" </dev/null
NETS="mlp_control_sa mlp_control_sf" scripts/spot_a11_k1.sh
scripts/trained_latency.sh
echo "=== profiles (non-yolov8) $(date -Is)"
MODELS="mlp_control mlp_control_sa mlp_control_sd mlp_control_sf dronet dronet_sb dronet_sc dronet_sd dronet_se dronet_sf dronet_sg fastdepth" scripts/profile_a8.sh
export PFX=k1a8 STAGE=k1_a8 GEN=gen_k1c_a8 TUNED=tuned_a8
YOLO_READY=0
yolo_check() {
  [ $YOLO_READY = 1 ] && return 0
  [ -s $Y/MD5SUMS ] || return 1
  echo "=== A15 IRs present $(date -Is)"; (cd $Y && md5sum */int8/graph.json */int8/weights.npz */int8/io.npz) > logs/a15_yolo_ir_md5.txt
  NETS="yolov8_nano" NRUNS=4 TAG=a15spot NEWROOT=$Y scripts/spot_a11_k1.sh
  MODELS="yolov8_nano yolov8_nano_sc yolov8_nano_se yolov8_nano_sf yolov8_nano_sh" scripts/profile_a8.sh
  FAMS=3net,bimodal,control_mix,depth_contended,perception_heavy,saturation $P scripts/mk_specs_k1_a1.py
  YOLO_READY=1
}
FAMS=scale_ladder,tight_loop_hot $P scripts/mk_specs_k1_a1.py
cell() {  # family config
  local f=$1 g=$2 c=k1a8_$1_$2 rc
  STATIC=1 KEEP_BUILD=1 scripts/build_cpsat.sh $f $g; rc=$?
  if [ $f = depth_contended ] && [ $rc = 0 ]; then
    r=$($P scripts/depth_feasibility.py $c logs/build/${c}_cpsat.log xpurt/data/toplevel/vsros_k1/networks_$c.json); echo "$r"
    if echo "$r" | grep -q RESCALED; then rm -f bins/$c/sched_${c}_cpsat.json bins/$c/cpsat_status.txt; STATIC=1 KEEP_BUILD=1 scripts/build_cpsat.sh $f $g; rc=$?; fi
  fi
  [ $rc = 0 ] || { echo "$c CPSAT_FAILED"; return; }
  $LK bash -c "scripts/link_ros_from_cpsat.sh $f $g && scripts/build_tuned.sh $f $g && scripts/run_session.sh $f $g" || echo "$c SESSION_FAILED"
  rm -rf modelblaster/build/k1_xpurt_cp/_build/sched_${c}_cpsat
}
TODO=""; for g in full hetero quad; do for f in 3net bimodal control_mix depth_contended perception_heavy saturation scale_ladder tight_loop_hot; do TODO="$TODO $f:$g"; done; done
while [ -n "$(echo $TODO)" ]; do
  NEXT=""; ran=0
  for x in $TODO; do f=${x%%:*}; g=${x##*:}
    case $f in scale_ladder|tight_loop_hot) cell $f $g; ran=1 ;;
      *) if yolo_check; then cell $f $g; ran=1; else NEXT="$NEXT $x"; fi ;; esac
  done
  TODO="$NEXT"; [ -n "$(echo $TODO)" ] && [ $ran = 0 ] && { echo "holding yolov8 cells for A15 IRs $(date -Is)"; sleep 300; }
done
echo A8_DONE
