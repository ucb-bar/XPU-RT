#!/bin/bash
# A9 VENTUNO: stage our three backends (k3ir neon static, htp host + DSP skel, aocl) and the plans on the board under
# /home/arduino/vq/vsros/a9 (own dir; the NPU agent's /home/arduino/vq/hexagon is not touched), build htp / aocl there.
set -e
A=/scratch2/dima/vsros_sweep/a9_ventuno; MB=$A/modelblaster
export PATH=/usr/local/bin:/usr/bin:/bin
source /scratch/dima/ventuno/hexagon/sdk_env.sh
SSHO="-o BatchMode=yes -p 22624 -i $HOME/.ssh/ventuno_q"; SSH="ssh $SSHO arduino@127.0.0.1"; D=/home/arduino/vq/vsros/a9
S=$A/stage; rm -rf $S; mkdir -p $S/htp/sdkinc $S/bin $S/aocl/harness_k3ir/src $S/k3ir
cp $HEXAGON_SDK_ROOT/ipc/fastrpc/rpcmem/inc/rpcmem.h $S/htp/sdkinc/
cp $HEXAGON_SDK_ROOT/incs/{remote.h,dspqueue.h,HAP_farf.h,HAP_debug.h} $HEXAGON_SDK_ROOT/incs/stddef/{AEEStdDef.h,AEEStdErr.h} $S/htp/sdkinc/
H=$MB/harness_hexagon
cp $H/build/gen/mbhtp.h $H/build/gen/mbhtp_stub.c $H/src/*.c $H/src/*.h $H/build/libmbhtp_skel.so $S/htp/
cp $MB/harness_k3ir/src/kern_ref.c $MB/harness_k3ir/src/k3ir.h $S/htp/
cp $MB/harness_k3ir/build/k3ir_arm $S/bin/
rsync -a --exclude build $MB/harness_adreno/ $S/aocl/harness_adreno/
cp $MB/harness_k3ir/src/k3ir.h $MB/harness_k3ir/src/kern_ref.c $S/aocl/harness_k3ir/src/
# walker sources (native board build with htp + aocl kinds)
rsync -a --exclude build $MB/harness_k3ir/src $MB/harness_k3ir/Makefile $S/k3ir/
mkdir -p $S/runtime && cp $MB/runtime/mb_placement.[ch] $MB/runtime/*.h $S/runtime/ 2>/dev/null || true
cat > $S/htp/build.sh <<'EOS'
cd "$(dirname "$0")"
gcc -O2 -ffp-contract=off -fno-strict-aliasing -Wall -Wno-unused-function -Isdkinc -I. -o htp \
  htp_main.c htp_rt.c htp_kern.c kern_ref.c mbhtp_stub.c -L/home/arduino/vq/syslink -lcdsprpc -lm -ldl -lpthread 2>&1 | grep -v '^$' | grep -iv warning | head -20
ls -la htp | cut -c1-80
EOS
$SSH "mkdir -p $D"
rsync -a -e "ssh $SSHO" $S/ arduino@127.0.0.1:$D/
echo staged
