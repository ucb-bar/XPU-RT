#!/bin/bash
# Runs INSIDE the ros:jazzy-ros-base container on the board: build the A9 ROS 2 harness (ros_a9.cpp) against our
# kernels: k3ir + kern_neon.c (CPU), htp host side (NPU; libcdsprpc from the host, mounted at /opt/hostlib). No aocl
# (no network selects it: results/selection_table.csv).
set -e
source /opt/ros/jazzy/setup.bash
R=/home/arduino/vq/vsros/a9; OUT=${OUT:-ros_a9}; cd $R/ros; OD=o_$OUT; mkdir -p $OD
K=$R/k3ir/src; HX=$R/${HXDIR:-htp}; RT=$R/runtime
CF="-O2 -ffp-contract=off -fno-strict-aliasing -w -I$K -I$RT -march=armv8.2-a+dotprod+fp16 -DMODELBLASTER_PLATFORM_LINUX"
gcc $CF -mcpu=cortex-a78 -c $K/kern_neon.c -o $OD/kern_neon.o
gcc $CF -Dmain=k3ir_cli_main -c $K/k3ir.c -o $OD/k3ir.o
for f in kern_ref rowinv neon_stub; do gcc $CF -c $K/$f.c -o $OD/$f.o; done
gcc $CF -c $RT/mb_placement.c -o $OD/mb_placement.o
for f in htp_rt htp_kern mbhtp_stub $(test -f $HX/htp_q8.c && echo htp_q8); do gcc $CF -Dk3_kind_names=htp_k3_kind_names -I$HX/sdkinc -I$HX -c $HX/$f.c -o $OD/$f.o; done
gcc $CF -I/home/arduino/vq/qairt-2.45/include/QNN -c $K/xk_qnn.c -o $OD/xk_qnn.o    # QAIRT dlopen'ed (Q277 vendor-kernel unit)
H=/opt/ros/jazzy; INC=""; for d in $H/include/*/; do INC="$INC -I$d"; done
g++ -O2 -ffp-contract=off -std=c++17 -DNO_AOCL -I$K -I$HX -I$HX/sdkinc $INC -c ros_a9.cpp -o $OD/ros_a9.o
g++ $OD/*.o -pthread -o $OUT -L$H/lib -Wl,-rpath,$H/lib -L/opt/hostlib \
  -lrclcpp -lrcl -lrcutils -lrcpputils -lrmw -lrmw_implementation -lrosidl_runtime_c -lrosidl_typesupport_cpp \
  -llibstatistics_collector -ltracetools -lrcl_yaml_param_parser -lstatistics_msgs__rosidl_typesupport_cpp \
  -lrcl_interfaces__rosidl_typesupport_cpp -lbuiltin_interfaces__rosidl_typesupport_cpp \
  -lrosgraph_msgs__rosidl_typesupport_cpp -lrcl_logging_interface -l:libcdsprpc.so.1 -l:libdmabufheap.so.0 -lpthread -lm -ldl
md5sum ros_a9.cpp $OUT > MD5_$OUT
echo BUILD_OK
