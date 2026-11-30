#!/bin/bash
# ARBITER JOB (board k1): stage one cell on the board -- the board parts of link_ros_from_cpsat.sh / build_tuned.sh plus
# the XPU-RT binaries. Board only through $ARBITER_SSH; no board locks (the runner holds them).
#   arb_job_prep.sh <cell>
set -uo pipefail
export PATH=/usr/local/bin:/usr/bin:/bin
VS=/scratch2/dima/vsros_sweep/k1; CELL=$1; B=$VS/bins/$CELL; S="$ARBITER_SSH"
put() { cat "$1" | $S "cat > $2"; }   # file -> board path
$S "mkdir -p /root/dima_vsros_k1/ros /root/dima_vsros_k1/rost /root/dima_vsros_k1/xpurt" || exit 1
# default / pinned ROS harness (ros/ros2_k1_vs.cpp), compiled once on the board if the source changed
put $VS/ros/ros2_k1_vs.cpp /tmp/ros2_k1_vs.cpp.new
$S "cd /root/dima_vsros_k1/ros && if ! cmp -s /tmp/ros2_k1_vs.cpp.new ros2_k1_vs.cpp || [ ! -f ros2_k1_vs.o ]; then mv /tmp/ros2_k1_vs.cpp.new ros2_k1_vs.cpp; R=/opt/ros/jazzy_prebuilt; nice -n 10 g++ -std=c++17 -O2 \$(for d in \$R/include/*/; do echo -n \"-I\$d \"; done) -c ros2_k1_vs.cpp -o ros2_k1_vs.o; else rm -f /tmp/ros2_k1_vs.cpp.new; fi" || { echo PREP_ROS_COMPILE_FAIL; exit 1; }
LIBS='-lrclcpp -lrcl -lrcutils -lrmw -lrmw_implementation -lrcpputils -llibstatistics_collector -ltracetools -lrosidl_runtime_c -lrosidl_typesupport_cpp -lrcl_interfaces__rosidl_typesupport_cpp -lbuiltin_interfaces__rosidl_typesupport_cpp -lrosgraph_msgs__rosidl_typesupport_cpp -lstatistics_msgs__rosidl_typesupport_cpp -lrcl_yaml_param_parser -lament_index_cpp -pthread -lm'
RB=/root/dima_vsros_k1/ros/$CELL
tar -C $B/ros_objs -cf - . | $S "rm -rf $RB && mkdir -p $RB && tar -C $RB -xf -" || { echo PREP_ROS_PUT_FAIL; exit 1; }
$S "cd $RB && L=/opt/ros/jazzy_prebuilt/lib; nice -n 10 g++ -no-pie -o ros2_$CELL ../ros2_k1_vs.o *.o -L\$L -Wl,--disable-new-dtags,-rpath,\$L $LIBS && rm -f *.o && md5sum ros2_$CELL" > $B/ros_md5.txt || { echo PREP_ROS_LINK_FAIL; exit 1; }
# tuned ROS harness (ros/ros2_k1_vs_next.cpp, -DROS_TUNED_POOL)
put $VS/ros/ros2_k1_vs_next.cpp /root/dima_vsros_k1/rost/ros2_k1_vs_next.cpp.new
put $VS/modelblaster/runtime/modelblaster_pool/modelblaster_pool.h /root/dima_vsros_k1/rost/modelblaster_pool.h
$S "cd /root/dima_vsros_k1/rost && if ! cmp -s ros2_k1_vs_next.cpp.new ros2_k1_vs_next.cpp || [ ! -f ros2_k1_vs_tuned.o ]; then mv ros2_k1_vs_next.cpp.new ros2_k1_vs_next.cpp; R=/opt/ros/jazzy_prebuilt; nice -n 10 g++ -std=c++17 -O2 -DROS_TUNED_POOL -I. \$(for d in \$R/include/*/; do echo -n \"-I\$d \"; done) -c ros2_k1_vs_next.cpp -o ros2_k1_vs_tuned.o; else rm -f ros2_k1_vs_next.cpp.new; fi" || { echo PREP_TUNED_COMPILE_FAIL; exit 1; }
RT=/root/dima_vsros_k1/rost/$CELL
tar -C $B/rost_objs --exclude=stage --exclude='*.c' --exclude='*.rename' -cf - . | $S "rm -rf $RT && mkdir -p $RT && tar -C $RT -xf -" || { echo PREP_TUNED_PUT_FAIL; exit 1; }
$S "cd $RT && L=/opt/ros/jazzy_prebuilt/lib; nice -n 10 g++ -no-pie -o ros2t_$CELL ../ros2_k1_vs_tuned.o *.o -L\$L -Wl,--disable-new-dtags,-rpath,\$L $LIBS && rm -f *.o && md5sum ros2t_$CELL" > $B/rost_md5.txt || { echo PREP_TUNED_LINK_FAIL; exit 1; }
# XPU-RT static binaries
for x in xpurtcp_$CELL xpurtcpl_$CELL; do [ -x $B/$x ] && { put $B/$x /root/dima_vsros_k1/xpurt/$x && $S "chmod +x /root/dima_vsros_k1/xpurt/$x" || { echo PREP_XPURT_PUT_FAIL; exit 1; }; }; done
$S "md5sum /root/dima_vsros_k1/xpurt/xpurtcp*_$CELL" ; md5sum $B/xpurtcp*_$CELL
echo PREP_OK $CELL $(cut -c1-12 $B/ros_md5.txt) $(cut -c1-12 $B/rost_md5.txt)
