#!/bin/bash
# A9 VENTUNO step 2/3: every network x backend config, one vq_lock hold per network
for m in ${MODELS:-mlp_control mlp_control_sa mlp_control_sd mlp_control_sf dronet dronet_sb dronet_sc dronet_sd dronet_se dronet_sf dronet_sg fastdepth yolov8_nano yolov8_nano_sc yolov8_nano_se yolov8_nano_sf yolov8_nano_sh}; do
  /scratch/dima/ventuno/scripts/vq_lock.sh a9_bench_${TAG:-v1}_$m "bash vsros/a9/board/bench.sh ${STAGE:-nhwc} ${CFGS:-b1,b2,b4,l1,l2,l4,htp,aocl} $m"
  cat /scratch/dima/ventuno/logs/a9_bench_${TAG:-v1}_$m.log >> /scratch2/dima/vsros_sweep/a9_ventuno/logs/bench_${TAG:-v1}.log
done
