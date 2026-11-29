#!/bin/bash
# A12 trained FastDepth on the board: our backends (bench.sh), vendor QNN HTP w8a8 / fp16 contexts (vqrun, burst),
# NYU val outputs (654 frames vendor; chunk 0 = 82 frames for our neon / htp vs the host kern_ref run)
D=/home/arduino/vq/vsros/a9; F=$D/fd; cd $D
bash $D/board/bench.sh nhwc ${CFGS:-b1,b2,b4,l1,l2,l4,htp,aocl} fastdepth
for V in w8a8 fp16; do
  vqrun --ctx $F/ctx/fastdepth_$V.bin --inputs $F/held_list.txt --outdir $F/out_held_$V --iters 20 --warm 5 --perf burst 2>&1 | grep -E "RESULT|ERR" | sed "s/^/VENDOR held $V /"
  vqrun --ctx $F/ctx/fastdepth_$V.bin --inputs $F/val_list.txt --outdir $F/out_val_$V --iters 1 --warm 0 --perf burst 2>&1 | grep -E "RESULT|ERR" | sed "s/^/VENDOR val $V /"
done
P="models/fastdepth/nhwc.plan models/fastdepth/nhwc.wblob models/fastdepth/nhwc.cblob"
timeout 120 bin/k3ir_arm run $P --backend neon --cpus 0-3 --in $F/val_0.bin --out $F/val0_neon.bin | grep RESULT | sed "s/^/OURS val0 neon /"
timeout 120 env ADSP_LIBRARY_PATH=$D/htp htp/htp run $P --in $F/val_0.bin --iters 1 --warm 0 --out $F/val0_htp.bin | grep RESULT | sed "s/^/OURS val0 htp /"
