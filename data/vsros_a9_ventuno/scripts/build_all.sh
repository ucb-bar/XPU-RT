#!/bin/bash
# A9 VENTUNO: k3ir mixed int8 plans of every sweep network (a9_build.py), A8 banks.
A=/scratch2/dima/vsros_sweep/a9_ventuno; MB=$A/modelblaster; I=/scratch2/dima/vsros_sweep/a8_recal/inputs
export PATH=/usr/local/bin:/usr/bin:/bin PYTHONPATH=$MB/src:$MB OMP_NUM_THREADS=4; cd $MB
bank() { case $1 in
  mlp_control*) echo mlp_obs16;; dronet|dronet_se) echo idsia_112;; dronet_sb) echo idsia_48;; dronet_sc) echo idsia_64;;
  dronet_sd) echo idsia_80;; dronet_sf) echo idsia_128;; dronet_sg) echo idsia_144;; yolov8_nano) echo coco_160;;
  yolov8_nano_sc) echo coco_128;; yolov8_nano_se) echo coco_192;; yolov8_nano_sf) echo coco_224;; yolov8_nano_sh) echo coco_320;;
  fastdepth) echo nyu_128;; esac; }
one() { /scratch2/dima/k3_rt/venv/bin/python $A/scripts/a9_build.py $1 $I/$(bank $1).npz $A/builds > $A/logs/build_$1.log 2>&1; echo "$1 rc=$? $(grep A9BUILD $A/logs/build_$1.log)"; }
export -f one bank; export A I MB
printf '%s\n' ${MODELS:-mlp_control mlp_control_sa mlp_control_sd mlp_control_sf dronet dronet_sb dronet_sc dronet_sd dronet_se dronet_sf dronet_sg yolov8_nano yolov8_nano_sc yolov8_nano_se yolov8_nano_sf yolov8_nano_sh fastdepth} | xargs -P 4 -I{} bash -c 'one {}'
