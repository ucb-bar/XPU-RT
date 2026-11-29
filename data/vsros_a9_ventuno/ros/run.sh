#!/bin/bash
# run.sh MODELS NETS TRACE : one A9 ROS 2 run in the ros:jazzy-ros-base container (host network + IPC, all 8 CPUs,
# SCHED_OTHER; FastRPC device + dma heaps + the host libcdsprpc for the NPU nodes), container removed (--rm).
M=$1; NETS=$2; T=$3; mkdir -p "$(dirname $T)" ${T%.csv}_out
timeout -k 5 300 docker run --rm --network host --ipc host --cpuset-cpus 0-7 --user $(id -u):$(id -g) --group-add 125 --group-add $(getent group dmaheap | cut -d: -f3) \
  --device /dev/fastrpc-cdsp --device /dev/dma_heap/system --device /dev/dma_heap/qcom,system \
  -v /usr/lib/dsp:/usr/lib/dsp:ro -v /usr/lib/aarch64-linux-gnu/libcdsprpc.so.1.0.0:/opt/hostlib/libcdsprpc.so.1:ro -v /usr/lib/aarch64-linux-gnu/libcdsprpc.so.1.0.0:/opt/hostlib/libcdsprpc.so:ro \
  -v /usr/lib/aarch64-linux-gnu/libdmabufheap.so.0.0.0:/opt/hostlib/libdmabufheap.so.0:ro \
  -v /home/arduino/vq:/home/arduino/vq \
  -e HOME=/tmp -e ROS_LOG_DIR=/tmp/roslog -e ROS_TRACE_OUT=$T -e ROS_OUT_DIR=${T%.csv}_out -e ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST \
  -e ADSP_LIBRARY_PATH="/home/arduino/vq/vsros/a9/${HTPDIR:-htp};/home/arduino/vq/qairt-2.45/dsp;/usr/lib/dsp/cdsp;/usr/lib/dsp" \
  ros:jazzy-ros-base bash -c "echo container_shell_\$(grep Cpus_allowed_list /proc/self/status | tr -d '\t'); source /opt/ros/jazzy/setup.bash && export LD_LIBRARY_PATH=/opt/hostlib:/home/arduino/vq/qairt-2.45/lib:\$LD_LIBRARY_PATH && /home/arduino/vq/vsros/a9/ros/${ROSBIN:-ros_a9} --models=$M --nets=$NETS"
echo "ROS_RC=$?"
