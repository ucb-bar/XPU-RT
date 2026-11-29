#!/bin/bash
# run_ros.sh <bin dir>: the vsros ROS 2 family arm (one process, node + SingleThreadedExecutor + pinned thread per
# network; SCHED_OTHER). Env from runblock: K3RT_ARM_CFG, K3RT_RUN_PREFIX. ROS 2 Humble user-space unpack of k3_ros2.
D=$1
R=/root/dima_k3_ros2/ros/root; H=$R/opt/ros/humble
export LD_LIBRARY_PATH=$H/lib:$H/lib/riscv64-linux-gnu:$R/usr/lib/riscv64-linux-gnu
export AMENT_PREFIX_PATH=$H ROS_LOCALHOST_ONLY=1 ROS_DOMAIN_ID=${ROS_DOMAIN_ID:-88} ROS_LOG_DIR=$D/roslog
export RCUTILS_LOGGING_USE_STDOUT=0 RMW_IMPLEMENTATION=rmw_fastrtps_cpp
timeout 30 bash $H/bin/fastdds shm clean > $K3RT_RUN_PREFIX.shmclean 2>&1
exec $D/ros2_fam --cfg $K3RT_ARM_CFG --out $K3RT_RUN_PREFIX.trace.txt
