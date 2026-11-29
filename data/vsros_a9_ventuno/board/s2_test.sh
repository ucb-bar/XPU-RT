#!/bin/bash
D=/home/arduino/vq/vsros/a9; cd $D; OUT=ros_a9q8 HXDIR=htp_q8 bash board/rosbuild.sh
ROSBIN=ros_a9q8 HTPDIR=htp_q8 LEAD=15 bash ros/run_multi.sh $D/ros/models_legged_nav_tuned.txt "loco:neon:0:20000:50:4,viplanner:htp:-1:200000:5:1,da2_depth:htp:-1:500000:2:1,clipseg:htp:-1:0:1:1" $D/smoke/s2.csv
for f in $D/smoke/s2.*.stdout; do echo "$f $(grep -E 'DELIVERY|failed|WARNING' $f | tr '\n' ' ' | cut -c1-200)"; done
docker ps -q | wc -l
