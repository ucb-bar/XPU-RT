#!/bin/bash
D=/home/arduino/vq/vsros/a9; cd $D/smoke
for v in "loco:neon:0:20000:3:1" "loco:neon:-1:20000:3:1" "loco:neon:0:20000:3:4"; do t=$(echo $v | cut -d: -f3,6 | tr ':-' '_m')
 bash $D/ros/run.sh $D/ros/models_legged_nav.txt "$v" $D/smoke/rl_$t.csv > /dev/null 2>&1; done; ls $D/smoke | grep rl_
