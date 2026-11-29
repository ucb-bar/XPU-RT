#!/bin/bash
D=/home/arduino/vq/vsros/a9; cd $D/smoke
bash $D/board/walk.sh $D/smoke $D/walker/legged_nav.models $D/smoke/legged_auto.table wl --dump $D/smoke/dumpl
bash $D/ros/run.sh $D/ros/models_legged_nav.txt "$1" $D/smoke/rostl.csv > $D/smoke/rostl.stdout 2>&1; grep -E "AFFINITY|DELIVERY|ROS_RC|rror" $D/smoke/rostl.stdout
docker ps -q
