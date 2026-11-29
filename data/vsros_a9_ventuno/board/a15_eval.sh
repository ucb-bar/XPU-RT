#!/bin/bash
# A15: vendor QNN HTP candidates of one network on the A8 held set: w8a8 recalibrated (a15) and the A7 fp16 context
n=$1; D=/home/arduino/vq/vsros/a9/a15/$n; S=/home/arduino/vq/vsros/a7/m/$n
vqrun --ctx $D/ctx/${n}_w8a8.bin --inputs $D/held_list.txt --outdir $D/out_w8a8 --iters 20 --warm 5 --perf burst 2>&1 | grep -E "RESULT iters|ERR" | sed "s/^/A15 $n htp_w8a8_a15 /"
vqrun --ctx $S/ctx/${n}_fp16.bin --inputs $D/held_list.txt --outdir $D/out_fp16 --iters 20 --warm 5 --perf burst 2>&1 | grep -E "RESULT iters|ERR" | sed "s/^/A15 $n htp_fp16 /"
