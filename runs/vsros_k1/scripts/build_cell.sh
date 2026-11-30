#!/bin/bash
# Build one K1 cell, both arms, from the clean tree (no board runs except the ROS link on the board).
#   build_cell.sh <family> <config>
# XPU-RT arm: run_xpurt_schedule.py --solver auto --time-limit 120 --profiled --core-time-price auto
#   (one configuration for every cell), spec networks_k1v_<fam>_<cfg>.json (singletons = unsharded),
#   walker built by ModelBlaster scripts/run_xpurt_k1.sh (MB_XPURT_BUILD_ONLY=1) from the PROFILED IRs
#   (--staged-ir build/k1/<m>/int8: same graph/weights/goldens as the solver's profiles).
# ROS 2 arm: registry + the walker build's own per-model objects, linked on the board against
#   /opt/ros/jazzy_prebuilt (ros2_k1_vs.o compiled there once).
set -uo pipefail
source /scratch2/dima/vsros_sweep/k1/env.sh
FAM=$1; CFG=$2; CELL=${PFX:-k1v}_${FAM}_${CFG}
SPEC=$XPURT_ROOT/data/toplevel/vsros_k1/networks_$CELL.json
B=$VS/bins/$CELL; mkdir -p $B $VS/logs/build
LOG=$VS/logs/build/$CELL.log; : > $LOG
[ -f "$SPEC" ] || { echo "$CELL NO_SPEC"; exit 1; }
MODELS=$($PY -c "import json;print(','.join(json.load(open('$SPEC'))['networks']))")
# ---- solve
cd $XPURT_ROOT
export OMP_NUM_THREADS=4
SOUT=schedules/scheduled_networks_${CELL}_auto_profiled.json
if [ ! -s $B/sched_$CELL.json ]; then
  timeout 1800 nice -n 5 $PY scripts/run_xpurt_schedule.py --networks-json $SPEC --solver auto \
      --time-limit 120 --profiled --core-time-price auto >> $LOG 2>&1 || { echo "$CELL SOLVE_FAIL"; tail -5 $LOG; exit 1; }
  cp $SOUT $B/sched_$CELL.json
  rm -f plots/networks_${CELL}_auto_profiled*.png
fi
# ---- XPU-RT walker build
cd $MB_ROOT
STG=""; for m in ${MODELS//,/ }; do STG="$STG --staged-ir $m:$MB_ROOT/build/${STAGE:-k1}/$m/int8"; done
MB_XPURT_BUILD_ONLY=1 timeout 3600 bash scripts/run_xpurt_k1.sh --schedule $B/sched_$CELL.json \
    --models $MODELS --backends rvv_x60,rvv_x60 --quant int8 --jobs 8 $STG >> $LOG 2>&1 \
    || { echo "$CELL XPURT_BUILD_FAIL"; tail -8 $LOG; exit 1; }
BD=$MB_ROOT/build/k1_xpurt/_build/sched_$CELL
cp $BD/xpurt_harness $B/xpurt_$CELL
mkdir -p $B/golden; for m in ${MODELS//,/ }; do cp build/k1_xpurt/$m/int8/rvv_x60/test_golden.bin $B/golden/$m.bin; done
# ---- ROS 2 build: registry + the same per-model objects
W=$BD/xpurt_harness.d
R=$B/ros_objs; rm -rf $R; mkdir -p $R
$PY $VS/scripts/mk_ros_registry.py $R/ros_registry.c ${MODELS//,/ }
REN=""; for m in ${MODELS//,/ }; do REN="$REN $($PY -m modelblaster.pipeline.backend_rename --ir build/k1_xpurt/$m/int8/graph.json --backend rvv_x60 --separator ' ')"; done
${CROSS}gcc -O2 -std=gnu11 -D_GNU_SOURCE -DMB_PLATFORM_POSIX -DMODELBLASTER_DISABLE_UNMANGLED \
   -I$MB_ROOT/runtime -I$MB_ROOT/runtime/modelblaster_pool -iquote $W/stage $REN \
   -c $R/ros_registry.c -o $R/ros_registry.o >> $LOG 2>&1 || { echo "$CELL REGISTRY_FAIL"; tail -5 $LOG; exit 1; }
for o in $W/*.o; do case $(basename $o) in xpurt_main.o|xpurt_sched.o) ;; *) cp $o $R/;; esac; done
( cd $R && md5sum *.o > objs.md5 )
RB=/root/dima_vsros_k1/ros/$CELL
[ "${SKIP_ROS_LINK:-0}" = 1 ] && { echo "$CELL HOST_BUILT (ROS link deferred)"; exit 0; }
# ros2_k1_vs.o: compiled once on the board (native g++, /opt/ros/jazzy_prebuilt headers) if absent.
timeout 120 scp -q $VS/ros/ros2_k1_vs.cpp k1:/tmp/ros2_k1_vs.cpp.new </dev/null
timeout 900 ssh k1 "mkdir -p /root/dima_vsros_k1/ros && cd /root/dima_vsros_k1/ros && if ! cmp -s /tmp/ros2_k1_vs.cpp.new ros2_k1_vs.cpp || [ ! -f ros2_k1_vs.o ]; then mv /tmp/ros2_k1_vs.cpp.new ros2_k1_vs.cpp; R=/opt/ros/jazzy_prebuilt; nice -n 10 g++ -std=c++17 -O2 \$(for d in \$R/include/*/; do echo -n \"-I\$d \"; done) -c ros2_k1_vs.cpp -o ros2_k1_vs.o; else rm -f /tmp/ros2_k1_vs.cpp.new; fi" </dev/null >> $LOG 2>&1 || { echo "$CELL ROS_COMPILE_FAIL"; exit 1; }
tar -C $R -cf - . | timeout 300 ssh k1 "rm -rf $RB && mkdir -p $RB && tar -C $RB -xf -" || { echo "$CELL ROS_SCP_FAIL"; exit 1; }
timeout 900 ssh k1 "cd $RB && L=/opt/ros/jazzy_prebuilt/lib; nice -n 10 g++ -no-pie -o ros2_$CELL ../ros2_k1_vs.o *.o -L\$L -Wl,--disable-new-dtags,-rpath,\$L -lrclcpp -lrcl -lrcutils -lrmw -lrmw_implementation -lrcpputils -llibstatistics_collector -ltracetools -lrosidl_runtime_c -lrosidl_typesupport_cpp -lrcl_interfaces__rosidl_typesupport_cpp -lbuiltin_interfaces__rosidl_typesupport_cpp -lrosgraph_msgs__rosidl_typesupport_cpp -lstatistics_msgs__rosidl_typesupport_cpp -lrcl_yaml_param_parser -lament_index_cpp -pthread -lm && rm -f *.o && md5sum ros2_$CELL" </dev/null > $B/ros_md5.txt 2>>$LOG \
   || { echo "$CELL ROS_LINK_FAIL"; tail -15 $LOG; exit 1; }
md5sum $B/xpurt_$CELL $B/sched_$CELL.json > $B/xpurt_md5.txt
echo "$CELL BUILT models=$MODELS xpurt=$(cut -c1-12 $B/xpurt_md5.txt | head -1) ros=$(cut -c1-12 $B/ros_md5.txt)"
