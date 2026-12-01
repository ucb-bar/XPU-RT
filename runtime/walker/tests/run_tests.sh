#!/bin/bash
# Canonical walker tests without boards.
#   tests/run_tests.sh MB=<ModelBlaster checkout> [DC16=<vsros-a9-k3-dc16 checkout>] [MODELS=<dir with models.txt>]
#        [CROSS=<riscv64 linux prefix>] [SPIKE=<spike>] [PK=<pk>] [QEMU_USER=<qemu-riscv64>] [WORK=<dir>]
# host: k3mm's tests_mm on the canonical build and on k3mm built from the same sources, the parity test (MODELS);
# riscv64: Spike + pk one-walker table (--walker-inline 1), qemu-riscv64 user walker + parity tests.
# Zephyr: see tests/zephyr_app/CMakeLists.txt (west / cmake build for qemu_riscv64/qemu_virt_riscv64/smp).
set -e
for a in "$@"; do export "$a"; done
X=$(cd "$(dirname "$0")/.." && pwd)
WORK=${WORK:-$PWD/xw_test_work}
mkdir -p "$WORK"
make -C "$X" -s host ref MB="$MB"
( cd "$MB/harness_k3ir" && python3 tests_mm/test_walker_host.py "$X/build/k3ir_host" "$WORK/walker_canon" | tail -1
  python3 tests_mm/test_walker_host.py "$X/build/k3mm_ref_host" "$WORK/walker_ref" | tail -1 )
if [ -n "$MODELS" ]; then
  python3 "$X/tests/host/test_parity_k3mm.py" "$X/build/k3ir_host" "$X/build/k3mm_ref_host" "$MODELS" "$WORK/parity" | tail -1
fi
if [ -n "$DC16" ]; then
  make -C "$X" -s host ref MB="$DC16"
  ( cd "$DC16/harness_k3ir" && python3 tests_mm/test_dc_table_host.py "$X/build/k3ir_host" "$WORK/dc_table" | tail -1 )
fi
if [ -n "$CROSS" ] && [ -n "$QEMU_USER" ]; then
  make -C "$X" -s spike spike_ref MB="$MB" CROSS="$CROSS"
  for b in k3ir_spike k3mm_ref_spike; do
    printf '#!/bin/sh\nexec %s -cpu rv64,v=true,vlen=256,elen=64,Zfh=true,x-zvfh=true,zicboz=true,zba=true,zbb=true,zbs=true %s "$@"\n' \
      "$QEMU_USER" "$X/build/$b" > "$WORK/q_$b"; chmod +x "$WORK/q_$b"
    ( cd "$MB/harness_k3ir" && python3 tests_mm/test_walker_host.py "$WORK/q_$b" "$WORK/qwalker_$b" | tail -1 )
  done
fi
