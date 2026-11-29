#!/bin/bash
# run_multi.sh MODELS NETS TRACE : S2 layout, one ROS 2 process (container) per node, common t0 = now + LEAD s
# (CLOCK_MONOTONIC is shared by the containers of one host); per-node traces merged into TRACE.
M=$1; NETS=$2; T=$3; LEAD=${LEAD:-12}; mkdir -p "$(dirname $T)" ${T%.csv}_out
T0=$(python3 -c "import time;print(int((time.monotonic()+$LEAD)*1e9))")
i=0; P=()
for tok in ${NETS//,/ }; do
  n=${tok%%:*}
  timeout -k 5 300 docker run --rm --network host --ipc host --cpuset-cpus 0-7 --user $(id -u):$(id -g) --group-add 125 --group-add $(getent group dmaheap | cut -d: -f3) \
    --device /dev/fastrpc-cdsp --device /dev/dma_heap/system --device /dev/dma_heap/qcom,system \
    -v /usr/lib/dsp:/usr/lib/dsp:ro -v /usr/lib/aarch64-linux-gnu/libcdsprpc.so.1.0.0:/opt/hostlib/libcdsprpc.so.1:ro -v /usr/lib/aarch64-linux-gnu/libcdsprpc.so.1.0.0:/opt/hostlib/libcdsprpc.so:ro \
    -v /usr/lib/aarch64-linux-gnu/libdmabufheap.so.0.0.0:/opt/hostlib/libdmabufheap.so.0:ro -v /home/arduino/vq:/home/arduino/vq \
    -e HOME=/tmp -e ROS_LOG_DIR=/tmp/roslog -e ROS_TRACE_OUT=${T%.csv}.$n.csv -e ROS_OUT_DIR=${T%.csv}_out -e ROS_T0_NS=$T0 -e ROS_HTP_SHARE=1 -e ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST \
    -e ADSP_LIBRARY_PATH="/home/arduino/vq/vsros/a9/${HTPDIR:-htp};/home/arduino/vq/qairt-2.45/dsp;/usr/lib/dsp/cdsp;/usr/lib/dsp" \
    ros:jazzy-ros-base bash -c "source /opt/ros/jazzy/setup.bash && export LD_LIBRARY_PATH=/opt/hostlib:/home/arduino/vq/qairt-2.45/lib:\$LD_LIBRARY_PATH && /home/arduino/vq/vsros/a9/ros/${ROSBIN:-ros_a9} --models=$M --nets=$tok" > ${T%.csv}.$n.stdout 2>&1 &
  P+=($!)
done
rc=0; for p in "${P[@]}"; do wait $p || rc=$?; done
{ echo "net,instance,dispatch,hart,release_ns,start_ns,end_ns"; for f in ${T%.csv}.*.csv; do tail -n +2 $f; done; } > $T
cat ${T%.csv}.*.stdout > ${T%.csv}.stdout.all
echo "ROS_RC=$rc"
