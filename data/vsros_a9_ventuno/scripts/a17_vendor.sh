#!/bin/bash
B=/home/arduino/vq/vsros
for ns in dronet:112 dronet_sb:48 dronet_sc:64 dronet_sd:80 dronet_se:112 dronet_sf:128 dronet_sg:144 yolov8_nano_sc:128 yolov8_nano_se:192 yolov8_nano_sf:224; do
  n=${ns%%:*}; s=${ns#*:}; d=dronet; [[ $n == yolov8* ]] && d=yolo
  /scratch/dima/ventuno/scripts/vq_lock.sh a9_a17v_$n "bash $B/a9/board/a17_vendor.sh $n $s $d" > /dev/null
  grep A17V /scratch/dima/ventuno/logs/a9_a17v_$n.log
done
echo A17V_DONE
