#!/bin/bash
# garden: stage_htp.sh : build the DSP skel of the vq-rt-gantt ModelBlaster worktree (branch vq-rt-gantt off vq-lang) and
# stage the htp host sources + skel + stub + SDK headers in stage/htp (local only, Qualcomm licence: never commit).
set -e
H=/scratch2/dima/vq_rt_gantt/mb/harness_hexagon; S=/scratch2/dima/vq_rt_gantt/stage/htp
cd $H; ./build_dsp.sh >/dev/null 2>&1 || { ./build_dsp.sh 2>&1 | grep -i error; exit 1; }
source /scratch/dima/ventuno/hexagon/sdk_env.sh
rm -rf $S; mkdir -p $S/sdkinc
cp $HEXAGON_SDK_ROOT/ipc/fastrpc/rpcmem/inc/rpcmem.h $S/sdkinc/
cp $HEXAGON_SDK_ROOT/incs/{remote.h,dspqueue.h,HAP_farf.h,HAP_debug.h} $HEXAGON_SDK_ROOT/incs/stddef/{AEEStdDef.h,AEEStdErr.h} $S/sdkinc/
cp build/gen/mbhtp.h build/gen/mbhtp_stub.c src/*.c src/*.h build/libmbhtp_skel.so tools/board_build.sh $S/
cp ../harness_k3ir/src/kern_ref.c ../harness_k3ir/src/k3ir.h $S/
chmod -R a+rX $S
md5sum $S/libmbhtp_skel.so
