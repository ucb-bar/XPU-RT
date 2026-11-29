#!/bin/bash
# PREDECLARE A15 (Q301): recalibrate the VENTUNO vendor QNN HTP w8a8 builds of the A7 / A10 arms on the A8 banks
# (32 samples; the A7 builds used one sample, a7/m/<net>/cal_list.txt). Same converter / quantizer flags (a7/bin/build_ctx.sh).
A=/scratch2/dima/vsros_sweep/a9_ventuno; I=/scratch2/dima/vsros_sweep/a8_recal/inputs; S=/scratch2/dima/vsros_sweep/ventuno/a7/m
P=/scratch2/dima/k3_rt/venv/bin/python
bank() { case $1 in dronet|dronet_se) echo idsia_112;; dronet_sb) echo idsia_48;; dronet_sc) echo idsia_64;; dronet_sd) echo idsia_80;;
  dronet_sf) echo idsia_128;; dronet_sg) echo idsia_144;; yolov8_nano) echo coco_160;; yolov8_nano_sc) echo coco_128;;
  yolov8_nano_se) echo coco_192;; yolov8_nano_sf) echo coco_224;; esac; }
one() {
  n=$1; D=$A/a15/$n; mkdir -p $D/cal $D/held; cp $S/$n/$n.onnx $D/
  $P - <<EOP
import numpy as np
b = np.load("$I/$(bank $n).npz"); L, H = [], []
for i, c in enumerate(b["calib"]):
    c.astype(np.float32).tofile(f"$D/cal/c{i:02d}.raw"); L.append(f"input:=$D/cal/c{i:02d}.raw")
for i, h in enumerate(b["held"]):
    h.astype(np.float32).tofile(f"$D/held/h{i}.raw"); H.append(f"input:=/home/arduino/vq/vsros/a9/a15/$n/held/h{i}.raw")
open("$D/cal_list.txt", "w").write("\n".join(L) + "\n"); open("$D/held_list.txt", "w").write("\n".join(H) + "\n")
EOP
  GRAPH=${n}_fp32 /scratch2/dima/vsros_sweep/ventuno/a7/bin/build_ctx.sh $D $n w8a8 > $D/build.log 2>&1; echo "$n rc=$? $(tail -1 $D/build.log | cut -c1-90)"
}
export -f one bank; export A I S P
printf '%s\n' ${NETS:-dronet dronet_sb dronet_sc dronet_sd dronet_se dronet_sf dronet_sg yolov8_nano yolov8_nano_sc yolov8_nano_se yolov8_nano_sf} | xargs -P 3 -I{} bash -c 'one {}'
