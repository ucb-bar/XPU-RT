#!/bin/bash
# run_ros_a7s.sh FAM NAME : A7 ROS 2 + best existing runtime, one ros2_ort_synth process per node (cfg/a7_FAM.cfg:
# NODE PERIOD_MS N_INST DEADLINE_MS -- job args), common T0 = now + LEAD s, nodes started one after another (next
# after READY), SCHED_OTHER, no affinity, Fast DDS.
FAM=$1; N=$2; LEAD=${LEAD:-45}
A=/root/dima_vsros_a7/legged; cd $A
O=$A/x/out/$N; rm -rf $O; mkdir -p $O
R=/root/dima_k3_ros2/ros/root; H=$R/opt/ros/humble
export LD_LIBRARY_PATH=$H/lib:$H/lib/riscv64-linux-gnu:$R/usr/lib/riscv64-linux-gnu
export AMENT_PREFIX_PATH=$H ROS_LOCALHOST_ONLY=1 ROS_DOMAIN_ID=94 ROS_LOG_DIR=$O/roslog RCUTILS_LOGGING_USE_STDOUT=0
export RMW_IMPLEMENTATION=rmw_fastrtps_cpp
timeout 30 bash $H/bin/fastdds shm clean > $O/shmclean 2>&1
T0=$(( $(python3 -c 'import time; print(time.clock_gettime_ns(time.CLOCK_MONOTONIC))') + LEAD * 1000000000 ))
echo $T0 > $O/t0
pids=""
while read -r node per ni dl dd rest; do
  [ -z "$node" ] || [ "${node:0:1}" = "#" ] && continue
  timeout -s KILL 150 /root/dima_vsros_a7/board/ros2_ort_synth --node $node --period-ms $per --n-inst $ni --deadline-ms $dl \
    --t0-ns $T0 --trace $O/$node.csv --out $O/$node.out -- $rest > $O/$node.log 2>&1 &
  p=$!; pids="$pids $p"
  # start the next node only after this one has built its sessions and warmed up (READY): concurrent SpaceMIT EP
  # session construction in several processes segfaulted (da2, first legged_nav run)
  for i in $(seq 900); do grep -q "^READY" $O/$node.log 2>/dev/null && break; kill -0 $p 2>/dev/null || break; sleep 0.1; done
done < cfg/a7_$FAM.cfg
rc=0; for p in $pids; do wait $p || rc=1; done
echo "$N rc=$rc"; grep -h -E "^RESULT|rror|signal|Killed|setup" $O/*.log | head -20
exit $rc
