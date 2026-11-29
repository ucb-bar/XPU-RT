#!/bin/bash
# a17_vendor.sh NET RES KIND : both vendor contexts (A15 w8a8, A7 fp16) of one network on its A17 evaluation set
B=/home/arduino/vq/vsros; n=$1; s=$2; d=$3; mkdir -p $B/a9/a17/out
for v in w8a8 fp16; do
  C=$B/a7/m/$n/ctx/${n}_fp16.bin; [ $v = w8a8 ] && C=$B/a9/a15/$n/ctx/${n}_w8a8.bin
  rm -rf $B/a9/a17/out/${n}_$v; mkdir -p $B/a9/a17/out/${n}_$v
  vqrun --ctx $C --inputs $B/a9/a17/$d/list$s.txt --outdir $B/a9/a17/out/${n}_$v --iters 1 --warm 0 --perf burst 2>&1 | grep -E "RESULT iters|ERR" | sed "s/^/A17V ${n}_$v /"
  echo "A17V ${n}_$v files $(ls $B/a9/a17/out/${n}_$v | wc -l)"
done
