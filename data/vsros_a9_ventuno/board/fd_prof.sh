#!/bin/bash
D=/home/arduino/vq/vsros/a9; cd $D; P="models/fastdepth/nhwc.plan models/fastdepth/nhwc.wblob models/fastdepth/nhwc.cblob"
bin/k3ir_arm run $P --backend neon --cpus 0-3 --in models/fastdepth/calib0.bin --iters 3 --warm 1 --prof > out/fd_prof_neon.log 2>&1
grep -E "^PROF_KIND|^RESULT" out/fd_prof_neon.log
env ADSP_LIBRARY_PATH=$D/htp HTP_PROF=1 htp/htp run $P --in models/fastdepth/calib0.bin --iters 3 --warm 1 --prof > out/fd_prof_htp.log 2>&1; grep -E "^RESULT|HTP_PREPARE" out/fd_prof_htp.log
