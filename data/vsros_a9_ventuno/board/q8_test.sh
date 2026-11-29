#!/bin/bash
D=/home/arduino/vq/vsros/a9; cd $D/htp_q8
gcc -O2 -ffp-contract=off -fno-strict-aliasing -w -Isdkinc -I. -o htp htp_main.c htp_rt.c htp_kern.c htp_q8.c kern_ref.c mbhtp_stub.c -L/home/arduino/vq/syslink -lcdsprpc -lm -ldl -lpthread 2>&1 | head -5
P=$D/models/viplanner_q8/vipl_q8_calw_S1
ADSP_LIBRARY_PATH=$D/htp_q8 timeout 60 ./htp run $P.plan $P.wblob $P.cblob --in $D/models/viplanner/in1.bin --iters 20 --warm 5 2>&1 | grep -E "RESULT|fail|rror" | head -5
M=$D/models/da2_depth/pk; ADSP_LIBRARY_PATH=$D/htp_q8 timeout 60 ./htp run $M.plan $M.wblob $M.cblob --in $D/models/da2_depth/in1.bin --iters 3 --warm 1 2>&1 | grep -E "RESULT|fail|rror" | head -3
