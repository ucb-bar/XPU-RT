#!/bin/bash
cd /scratch2/dima/vsros_sweep/a9_ventuno
while kill -0 5933 2>/dev/null; do sleep 20; done
CORES_OVR="B=0,1,2,3;L=4,5,6,7" BATCHES="b4a mlp_control,mlp_control_sa,mlp_control_sd,mlp_control_sf,dronet,dronet_sb,dronet_sc,dronet_sd,dronet_se,dronet_sf,dronet_sg,yolov8_nano,yolov8_nano_sc,yolov8_nano_se,yolov8_nano_sf,yolov8_nano_sh B=4" scripts/profile_periodic_b4.sh
CORES_OVR="B=0,1,2,3;L=4,5,6,7" BATCHES="b4b fastdepth,loco,viplanner,da2_depth,clipseg B=4" scripts/profile_periodic_b4.sh
