#!/bin/bash
# Canonical walker tests without boards.
#   tests/run_tests.sh MB=<ModelBlaster checkout> [DC16=<vsros-a9-k3-dc16 checkout>] [MODELS=<dir with models.txt>]
#        [CROSS=<riscv64 linux prefix>] [SPIKE=<spike>] [PK=<pk>] [QEMU_USER=<qemu-riscv64>] [WORK=<dir>]
# host: the priority-shedding test (synth executor), the interpreter's tests_mm on the canonical build and on the legacy
# interpreter walker built from the same sources, the parity test (MODELS);
# riscv64: Spike + pk one-walker table (--walker-inline 1), qemu-riscv64 user walker + parity tests.
# Zephyr: see tests/zephyr_app/CMakeLists.txt (west / cmake build for qemu_riscv64/qemu_virt_riscv64/smp).
set -e
for a in "$@"; do export "$a"; done
X=$(cd "$(dirname "$0")/.." && pwd)
WORK=${WORK:-$PWD/xw_test_work}
MBI=$([ -d "$MB/interp" ] && echo "$MB/interp" || echo "$MB/harness_k3ir")   # plan interpreter dir (either layout)
mkdir -p "$WORK"
make -C "$X" -s host ref xwsynth MB="$MB"
python3 "$X/tests/host/test_shed.py" "$X/build/xwsynth_host" "$WORK/shed" | tail -1
python3 "$X/tests/host/test_defer.py" "$X/build/xwsynth_host" "$WORK/defer" | tail -1
python3 "$X/tests/host/test_events.py" "$X/build/xwsynth_host" "$WORK/events" | tail -1
( cd "$MBI" && python3 tests_mm/test_walker_host.py "$X/build/xw_interp_host" "$WORK/walker_canon" | tail -1
  python3 tests_mm/test_walker_host.py "$X/build/legacy_ref_host" "$WORK/walker_ref" | tail -1 )
if [ -n "$MODELS" ]; then
  python3 "$X/tests/host/test_parity_legacy.py" "$X/build/xw_interp_host" "$X/build/legacy_ref_host" "$MODELS" "$WORK/parity" | tail -1
  # VENTUNO device additions (hddpm, early wakeup, one NPU across H lanes, env lines) on the htp host mock
  make -C "$X" -s host_htpmock MB="$MB"
  python3 "$X/tests/host/test_vq_devices.py" "$X/build/xw_interp_host_htpmock" "$MODELS" "$WORK/vq_devices" | tail -1
fi
if [ -n "$DC16" ]; then
  make -C "$X" -s host ref MB="$DC16"
  ( cd "$([ -d "$DC16/interp" ] && echo "$DC16/interp" || echo "$DC16/harness_k3ir")" && python3 tests_mm/test_dc_table_host.py "$X/build/xw_interp_host" "$WORK/dc_table" | tail -1 )
fi
if [ -n "$CROSS" ] && [ -n "$QEMU_USER" ]; then
  make -C "$X" -s spike spike_ref MB="$MB" CROSS="$CROSS"
  for b in xw_interp_spike legacy_ref_spike; do
    printf '#!/bin/sh\nexec %s -cpu rv64,v=true,vlen=256,elen=64,Zfh=true,x-zvfh=true,zicboz=true,zba=true,zbb=true,zbs=true %s "$@"\n' \
      "$QEMU_USER" "$X/build/$b" > "$WORK/q_$b"; chmod +x "$WORK/q_$b"
    ( cd "$MBI" && python3 tests_mm/test_walker_host.py "$WORK/q_$b" "$WORK/qwalker_$b" | tail -1 )
  done
fi
