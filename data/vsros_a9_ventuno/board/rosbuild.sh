#!/bin/bash
docker run --rm -e OUT=${OUT:-ros_a9} -e HXDIR=${HXDIR:-htp} --network host --user $(id -u):$(id -g) -e HOME=/tmp -v /home/arduino/vq:/home/arduino/vq \
  -v /usr/lib/aarch64-linux-gnu/libcdsprpc.so.1.0.0:/opt/hostlib/libcdsprpc.so.1:ro \
  -v /usr/lib/aarch64-linux-gnu/libdmabufheap.so.0.0.0:/opt/hostlib/libdmabufheap.so.0:ro \
  ros:jazzy-ros-base bash /home/arduino/vq/vsros/a9/ros/build_in.sh 2>&1 | grep -E "error|BUILD_OK|undefined|multiple" | head -30
