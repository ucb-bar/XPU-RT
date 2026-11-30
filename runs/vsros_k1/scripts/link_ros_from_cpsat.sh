#!/bin/bash
# A10 (K1 full): ROS 2 binary (pinned/default harness, ros/ros2_k1_vs.cpp) linked on the board from the per-model
# objects of the cell's CP-SAT walker build (build_cpsat.sh with KEEP_BUILD=1; no auto solve for `full`).
#   link_ros_from_cpsat.sh <family> <config>
set -uo pipefail
source /scratch2/dima/vsros_sweep/k1/env.sh
FAM=$1; CFG=$2; CELL=${PFX:-k1v}_${FAM}_${CFG}
SPEC=$XPURT_ROOT/data/toplevel/vsros_k1/networks_$CELL.json
B=$VS/bins/$CELL; LOG=$VS/logs/build/${CELL}_roslink.log; : > $LOG
MODELS=$($PY -c "import json;print(','.join(json.load(open('$SPEC'))['networks']))")
W=$MB_ROOT/build/k1_xpurt_cp/_build/sched_${CELL}_cpsat/xpurt_harness.d
[ -d $W ] || { echo "$CELL NO_CPSAT_BUILD_DIR"; exit 1; }
mkdir -p $B/golden; for m in ${MODELS//,/ }; do cp $MB_ROOT/build/k1_xpurt_cp/$m/int8/rvv_x60/test_golden.bin $B/golden/$m.bin; done
R=$B/ros_objs; rm -rf $R; mkdir -p $R
cd $MB_ROOT
$PY $VS/scripts/mk_ros_registry.py $R/ros_registry.c ${MODELS//,/ }
REN=""; for m in ${MODELS//,/ }; do REN="$REN $($PY -m modelblaster.pipeline.backend_rename --ir build/k1_xpurt_cp/$m/int8/graph.json --backend rvv_x60 --separator ' ')"; done
${CROSS}gcc -O2 -std=gnu11 -D_GNU_SOURCE -DMB_PLATFORM_POSIX -DMODELBLASTER_DISABLE_UNMANGLED \
   -I$MB_ROOT/runtime -I$MB_ROOT/runtime/modelblaster_pool -iquote $W/stage $REN \
   -c $R/ros_registry.c -o $R/ros_registry.o >> $LOG 2>&1 || { echo "$CELL REGISTRY_FAIL"; tail -5 $LOG; exit 1; }
for o in $W/*.o; do case $(basename $o) in xpurt_main.o|xpurt_sched.o) ;; *) cp $o $R/;; esac; done
( cd $R && md5sum *.o > objs.md5 )
RB=/root/dima_vsros_k1/ros/$CELL
# Arbiter era: NO_BOARD=1 stops here (host part only); the board part runs as an arbiter job (arb_job_prep.sh).
[ "${NO_BOARD:-0}" = 1 ] && { echo "$CELL HOST_READY"; exit 0; }
timeout 120 scp -q $VS/ros/ros2_k1_vs.cpp k1:/tmp/ros2_k1_vs.cpp.new </dev/null
timeout 900 ssh k1 "mkdir -p /root/dima_vsros_k1/ros && cd /root/dima_vsros_k1/ros && if ! cmp -s /tmp/ros2_k1_vs.cpp.new ros2_k1_vs.cpp || [ ! -f ros2_k1_vs.o ]; then mv /tmp/ros2_k1_vs.cpp.new ros2_k1_vs.cpp; R=/opt/ros/jazzy_prebuilt; nice -n 10 g++ -std=c++17 -O2 \$(for d in \$R/include/*/; do echo -n \"-I\$d \"; done) -c ros2_k1_vs.cpp -o ros2_k1_vs.o; else rm -f /tmp/ros2_k1_vs.cpp.new; fi" </dev/null >> $LOG 2>&1 || { echo "$CELL ROS_COMPILE_FAIL"; exit 1; }
tar -C $R -cf - . | timeout 300 ssh k1 "rm -rf $RB && mkdir -p $RB && tar -C $RB -xf -" || { echo "$CELL ROS_SCP_FAIL"; exit 1; }
timeout 900 ssh k1 "cd $RB && L=/opt/ros/jazzy_prebuilt/lib; nice -n 10 g++ -no-pie -o ros2_$CELL ../ros2_k1_vs.o *.o -L\$L -Wl,--disable-new-dtags,-rpath,\$L -lrclcpp -lrcl -lrcutils -lrmw -lrmw_implementation -lrcpputils -llibstatistics_collector -ltracetools -lrosidl_runtime_c -lrosidl_typesupport_cpp -lrcl_interfaces__rosidl_typesupport_cpp -lbuiltin_interfaces__rosidl_typesupport_cpp -lrosgraph_msgs__rosidl_typesupport_cpp -lstatistics_msgs__rosidl_typesupport_cpp -lrcl_yaml_param_parser -lament_index_cpp -pthread -lm && rm -f *.o && md5sum ros2_$CELL" </dev/null > $B/ros_md5.txt 2>>$LOG || { echo "$CELL ROS_LINK_FAIL"; tail -10 $LOG; exit 1; }
echo "$CELL ROS_LINKED $(cut -c1-12 $B/ros_md5.txt)"
