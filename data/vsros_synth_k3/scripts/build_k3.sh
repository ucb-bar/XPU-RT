#!/bin/bash
# build_k3.sh: from the vsros-synth ModelBlaster worktree, with the SpacemiT toolchain v1.1.2 and the Makefile's flags:
#   build/k3ir_k3            static walker / driver binary (make k3), copied to board/up/k3ir_mm
#   build/lib/libk3ir.a      the same objects, not static, main renamed to k3ir_main (linked into the ROS 2 harness)
set -e
K=/scratch2/dima/vsros_sweep/k3_synth
CROSS=/scratch2/dima/misc_sw/merlin/riscv-tools-spacemit/spacemit-toolchain-linux-glibc-x86_64-v1.1.2/bin/riscv64-unknown-linux-gnu-
cd $K/modelblaster/harness_k3ir
make k3 CROSS=$CROSS > $K/logs/build_k3.log 2>&1
cp build/k3ir_k3 $K/board/up/k3ir_mm
RT=$K/modelblaster/runtime
COMMON="-O2 -ffp-contract=off -fno-strict-aliasing -Wall -Wno-unused-function -I src -I $RT -fno-pie"
L=build/lib; mkdir -p $L
for f in kern_ref kern_f16; do ${CROSS}gcc $COMMON -march=rv64gcv_zfh_zvfh_zicbop_zicboz -mabi=lp64d -c src/$f.c -o $L/$f.o; done
for f in src/k3ir.c src/k3mm.c src/rowinv.c src/kern_opt.c src/kern_attn.c $RT/mb_placement.c; do
  ${CROSS}gcc $COMMON -march=rv64gcv_zicbop_zicboz -mabi=lp64d -DMODELBLASTER_PLATFORM_LINUX -DMODELBLASTER_AI_CPUS=\"8-15\" \
    -c $f -o $L/$(basename ${f%.c}).o
done
${CROSS}objcopy --redefine-sym main=k3ir_main $L/k3ir.o $L/k3ir_lib.o
rm -f $L/libk3ir.a; ${CROSS}ar rcsD $L/libk3ir.a $L/k3ir_lib.o $L/k3mm.o $L/rowinv.o $L/kern_opt.o $L/kern_attn.o $L/mb_placement.o $L/kern_ref.o $L/kern_f16.o
cp $L/libk3ir.a $K/board/up/libk3ir.a
md5sum build/k3ir_k3 $L/libk3ir.a
