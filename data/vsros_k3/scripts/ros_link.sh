#!/bin/bash
# ros_link.sh <cell>: copy libk3rt.a to the board and link the ROS 2 family harness there (one niced g++ link, one core,
# under the board lock). Result: /root/dima_k3_vsros/bins/<cell>/ros2_fam (md5 echoed and recorded locally).
set -eo pipefail
export PATH=/usr/local/bin:/usr/bin:/bin
VS=/scratch2/dima/vsros_sweep/k3; CELL=$1; R=/root/dima_k3_vsros/bins/$CELL
ssh -o BatchMode=yes root@10.0.3.2 "mkdir -p $R"
scp -q $VS/bins/$CELL/libk3rt.a root@10.0.3.2:$R/
scp -q $VS/board/run_ros.sh root@10.0.3.2:/root/dima_k3_vsros/run_ros.sh
flock /scratch2/dima/mb_k3_ports/.board_queue ssh -o BatchMode=yes root@10.0.3.2 "chmod +x /root/dima_k3_vsros/run_ros.sh; cd $R && X=/root/dima_k3_ros2/ros/root; H=\$X/opt/ros/humble; \
  timeout 280 flock /root/dima_k3.lock nice -n 19 taskset -c 7 g++ -fno-pie -no-pie /root/dima_k3_vsros/board/ros2_fam_k3.o libk3rt.a -o ros2_fam -L\$H/lib -L\$X/usr/lib/riscv64-linux-gnu \
     -Wl,-rpath-link,\$H/lib -Wl,-rpath-link,\$H/lib/riscv64-linux-gnu -Wl,-rpath-link,\$X/usr/lib/riscv64-linux-gnu \
     -lrclcpp -lrcl -lrcutils -lrcpputils -lrmw -lrmw_implementation \
     -lrosidl_runtime_c -lrosidl_typesupport_cpp -llibstatistics_collector -ltracetools -lrcl_yaml_param_parser \
     -lstatistics_msgs__rosidl_typesupport_cpp -lrcl_interfaces__rosidl_typesupport_cpp -lbuiltin_interfaces__rosidl_typesupport_cpp \
     -lrosgraph_msgs__rosidl_typesupport_cpp -lpthread -lm && rm -f libk3rt.a && md5sum ros2_fam" | tee $VS/bins/$CELL/ros2_fam.md5
