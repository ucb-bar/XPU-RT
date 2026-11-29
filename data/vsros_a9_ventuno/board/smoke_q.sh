#!/bin/bash
D=/home/arduino/vq/vsros/a9; cd $D/smoke
ROSBIN=ros_a9q bash $D/ros/run.sh $D/ros/models_legged_nav_tuned.txt "$1" $D/smoke/rosq.csv > $D/smoke/rosq.stdout 2>&1; grep -E "AFFINITY|DELIVERY|ROS_RC|rror|failed" $D/smoke/rosq.stdout | head; docker ps -q
