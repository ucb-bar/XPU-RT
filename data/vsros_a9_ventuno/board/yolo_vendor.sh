#!/bin/bash
Y=/home/arduino/vq/vsros/a9/yolo; vqrun --ctx $1 --inputs $Y/list500.txt --outdir $Y/$2 --iters 1 --warm 0 --perf burst 2>&1 | grep -E "RESULT|ERR" | sed "s/^/YV $2 /"
