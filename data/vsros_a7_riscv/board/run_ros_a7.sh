#!/bin/bash
# run_ros_a7.sh: PREDECLARE A7 arm on the K3 (ROS 2 Humble user-space unpack + vendor ONNX Runtime / SpaceMIT EP from
# /usr/lib, already on the board). Env from runblock: K3RT_ARM_CFG, K3RT_RUN_PREFIX. SCHED_OTHER, no affinity.
R=/root/dima_k3_ros2/ros/root; H=$R/opt/ros/humble
export LD_LIBRARY_PATH=$H/lib:$H/lib/riscv64-linux-gnu:$R/usr/lib/riscv64-linux-gnu
export AMENT_PREFIX_PATH=$H ROS_LOCALHOST_ONLY=1 ROS_DOMAIN_ID=${ROS_DOMAIN_ID:-89} ROS_LOG_DIR=/root/dima_vsros_a7/roslog
export RCUTILS_LOGGING_USE_STDOUT=0 RMW_IMPLEMENTATION=rmw_fastrtps_cpp
timeout 30 bash $H/bin/fastdds shm clean > $K3RT_RUN_PREFIX.shmclean 2>&1
exec /root/dima_vsros_a7/board/ros2_ort --cfg $K3RT_ARM_CFG --out $K3RT_RUN_PREFIX.trace.txt --board k3
