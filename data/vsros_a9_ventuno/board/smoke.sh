#!/bin/bash
D=/home/arduino/vq/vsros/a9; cd $D/smoke
bash $D/board/walk.sh $D/smoke $D/walker/3net.models $D/smoke/3net_auto.table w1 --dump $D/smoke/dump
bash $D/ros/run.sh $D/ros/models.txt "$1" $D/smoke/rost.csv > $D/smoke/rost.stdout 2>&1; tail -15 $D/smoke/rost.stdout
bash $D/ros/run.sh $D/ros/models.txt "$2" $D/smoke/rosd.csv > $D/smoke/rosd.stdout 2>&1; grep -E "AFFINITY|DELIVERY|VERIFY|ROS_RC|rror" $D/smoke/rosd.stdout
docker ps -q
