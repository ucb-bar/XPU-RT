#!/bin/bash
D=/home/arduino/vq/vsros/a9; M=$D/models/loco; cd $D/smoke
for v in "--cpus 0-3 --attn 1" "--cpus 0-1 --attn 1 --fuse-rowq" "--cpus 0 --attn 1 --fuse-rowq"; do
  t=$(echo $v | tr -d ' -'); $D/bin/k3ir_arm ddpm $M/pk.plan $M/pk.wblob $M/pk.cblob --win $M/win_5.bin --sched $M/sched_5.bin --temb $M/temb.bin --backend neon $v --iters 1 --out loco_$t.bin | grep RESULT
done
