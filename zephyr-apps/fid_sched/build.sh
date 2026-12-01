#!/bin/bash
# build.sh FT_DIR BUILD_DIR [firesim|spike]
set -e
FT=$(readlink -f $1); B=$(readlink -f -m $2); T=${3:-firesim}
source /scratch/dima/fidelity_sched/costs/firesim/scripts/env_fidsched.sh >/dev/null
CF=$(cd $MB && python -c "
from modelblaster.pipeline.backends import get
print(';'.join(get('gemmini_rvv').resolved_kernel_cflags('$MB')))")
A=/scratch/dima/fidelity_sched/zephyr/fid_sched
BRD=chipyard_riscv64/rocketchip_virt_riscv64; [ $T = spike ] && BRD=spike_riscv64
cd $ZEPHYR_BASE/..
west build -p -b $BRD $A --build-dir $B -- -DFT_DIR=$FT "-DDET_KERNEL_CFLAGS=$CF"
