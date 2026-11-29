#!/bin/bash
# run_ros_def.sh FAM NAME : A5 default ROS 2 arm: one ros2_synth process per node of family FAM, no affinity, no
# --cpus (k3ir default: one unplaced worker), no AI-thread registration, x100 kernels (cfg/FAM.ros blocks ignored);
# common origin T0 = CLOCK_MONOTONIC now + LEAD s. SCHED_OTHER, Fast DDS (rmw_fastrtps_cpp), localhost only.
# cfg line: NODE PERIOD_MS N_INST DEADLINE_MS CPUS BACKEND -- k3ir args (run|ddpm|chunk ... flags)
FAM=$1; N=$2; LEAD=${LEAD:-25}
cd /root/dima_k3_vsros_synth
O=out/$N; rm -rf $O; mkdir -p $O
R=/root/dima_k3_ros2/ros/root; H=$R/opt/ros/humble
export LD_LIBRARY_PATH=$H/lib:$H/lib/riscv64-linux-gnu:$R/usr/lib/riscv64-linux-gnu
export AMENT_PREFIX_PATH=$H ROS_LOCALHOST_ONLY=1 ROS_DOMAIN_ID=93 ROS_LOG_DIR=$O/roslog RCUTILS_LOGGING_USE_STDOUT=0
export RMW_IMPLEMENTATION=rmw_fastrtps_cpp
timeout 30 bash $H/bin/fastdds shm clean > $O/shmclean 2>&1
T0=$(( $(python3 -c 'import time; print(time.clock_gettime_ns(time.CLOCK_MONOTONIC))') + LEAD * 1000000000 ))
echo $T0 > $O/t0
grep '^cpu[0-9]' /proc/stat > $O/stat0
pids=""
while read -r node per ni dl cpus be dd rest; do
  [ -z "$node" ] || [ "${node:0:1}" = "#" ] && continue
  timeout -s KILL 120 ros/ros2_synth --node $node --period-ms $per --n-inst $ni --deadline-ms $dl --t0-ns $T0 \
    --trace $O/$node.csv -- $rest --backend x100 --warm 2 --period-ms ${per/#0/1000} \
    --out $O/$node.out > $O/$node.log 2>&1 &
  pids="$pids $!"
done < cfg/$FAM.ros
rc=0; for p in $pids; do wait $p || rc=1; done
grep '^cpu[0-9]' /proc/stat > $O/stat1
echo "$N rc=$rc"
grep -h -E "^RESULT|^OBSERVED|rror|signal|Killed|placement" $O/*.log | head -40
exit $rc
