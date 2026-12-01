#!/bin/bash
# build_all.sh: export the four networks (export.py, once) and build the context binaries the loop stages by default
# ($VQ_CTX) -> $VQ_DATA/models/<model>/ctx/<model>_<variant>.bin. Needs the $QNN_IMAGE image (Dockerfile).
#   clip w8a16          w8a8 breaks the ViT (16.6 % pixel agreement with fp32); w8a16 keeps 98.8 %
#   da2  fp16           w8a8 abs-rel 0.10, w8a16 slower and worse than fp16 (0.025)
#   vipl w8a8h1.25mix   w8a8 with every activation range widened 1.25x and the decoder in 16 bit: 2.5 cm keypoint error
#   yolo w8a8           same person boxes as fp32 on the held-out frames
set -e
H=$(cd "$(dirname "$0")" && pwd); M=${VQ_DATA:?set VQ_DATA}/models
[ -f $M/yolo/yolo.onnx ] || $ISAAC_PY $H/export.py
$H/build_ctx.sh $M/clip clip w8a16
$H/build_ctx.sh $M/da2 da2 fp16
$H/build_ctx.sh $M/yolo yolo w8a8
$H/build_ctx.sh $M/vipl vipl w8a8     # also writes vipl_fp32.dlc, which the headroom build calibrates from
MIX16='/ae/decoder/|fear|keypoints' VSUF=mix $H/build_headroom.sh $M/vipl vipl 8 1.25
chmod -R a+rX $M                      # arbiter jobs run as another user and read the contexts from here
ls -la $M/*/ctx/*.bin
