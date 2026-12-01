#!/bin/bash
# A7 legged: deployed k3ir builds (k3_synth models, k3ir_mm, flags of the cfg blocks) on the accuracy input sets
K=/root/dima_k3_vsros_synth; D=/root/dima_vsros_a7/legged/data; O=/root/dima_vsros_a7/legged/mbout; mkdir -p $O; cd $K
B=$K/k3ir_mm
timeout 120 $B run clip/mixed/pk.plan clip/mixed/pk.wblob clip/mixed/pk.cblob --in $D/clip.mb_in.bin --pool 1 --attn 6 --cpus 2-3 --backend x100 --iters 1 --warm 0 --out $O/clip.out > $O/clip.log 2>&1; echo clip $?
timeout 120 $B run da2/mixed/pk.plan da2/mixed/pk.wblob da2/mixed/pk.cblob --in $D/da2.mb_in.bin --pool 1 --attn 6 --cpus 4-7 --backend x100 --out $O/da2.out > $O/da2.log 2>&1; echo da2 $?
timeout 120 $B run vipl/mixed_nhwc/pk.plan vipl/mixed_nhwc/pk.wblob vipl/mixed_nhwc/pk.cblob --in $D/vipl.mb_in.bin --pool 1 --cpus 8-15 --backend a100 --out $O/vipl.out > $O/vipl.log 2>&1; echo vipl $?
timeout 120 $B ddpm dlm/int8/pk.plan dlm/int8/pk.wblob dlm/int8/pk.cblob --win $D/dlm.win_5.bin --sched $D/dlm.sched_5.bin --temb $D/dlm.temb.bin --pool 1 --fuse-rowq --attn 1 --cpus 0-1 --backend x100 --out $O/dlm.out > $O/dlm.log 2>&1; echo dlm $?
timeout 200 $B chunk svla/mixall/vision.plan svla/mixall/vision.wblob svla/mixall/vision.cblob svla/mixall/prefix.plan svla/mixall/prefix.wblob svla/mixall/prefix.cblob svla/mixall/step.plan svla/mixall/step.wblob svla/mixall/step.cblob --obs svla/obs_L6.bin --temb svla/temb.bin --steps 5 --pool 1 --attn 7 --cpus 4-7 --backend x100 --out $O/svla.out > $O/svla.log 2>&1; echo svla $?
grep -h RESULT $O/*.log
