#!/usr/bin/env bash
# Controlled co-runs for scripts/memctn_validate.py: real kernels (dronet-only and yolov8_nano-only walker
# schedules) next to tools/memcontend aggressor threads on the cores the schedule leaves free, under the board
# locks. Every run dir gets aggressors.json (per-thread achieved GB/s, l2_resident flag).
#
#   run_memctn_corun.sh <out_dir>
#
# Then:
#   python scripts/memctn_validate.py --spec <spec> --params <memctn file> ... \
#       --base <out>/dronet_base_run* --test <out>/dronet_sameL2X_read
#
# Env: as run_schedule_on_k3.sh (MODELBLASTER_ROOT, MODELBLASTER_K3_HOST, ...). Schedules:
# schedules/scheduled_k3memc_{dronet,yolo}_only_greedy_profiled.json (solve data/toplevel/k3memc_*.json first).
set -uo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
X="$(cd "${here}/../.." && pwd)"
R="$(realpath -m "${1:?usage: run_memctn_corun.sh <out_dir>}")"; mkdir -p "${R}"
HOST="${MODELBLASTER_K3_HOST:-k3}"
CROSS="${CROSS:-$("${X}/scripts/setup_spacemit_toolchain.sh" --path 2>/dev/null)}"
"${CROSS}gcc" -O3 -march=rv64gcv -pthread -static -o "${R}/memcontend" "${X}/tools/memcontend/memcontend.c" || exit 1
cd "${X}"
# shellcheck source=k3_board_lock.sh
source "${here}/k3_board_lock.sh"
until k3_lock_acquire 2>/dev/null; do sleep 30; done
export K3_LOCK_HELD=1
sleep 15                                   # login-session services started by the ssh logins settle
scp -q "${R}/memcontend" "${HOST}:/tmp/memctn_aggr"

run() {   # run <name> <schedule> <models> [cpus mode bytes]
    local name=$1 sched=$2 models=$3 cpus=${4:-} mode=${5:-read} bytes=${6:-67108864}
    echo "[$(date +%T)] ${name} ${cpus:+aggressors ${cpus} ${mode} ${bytes}}"
    if [[ -n ${cpus} ]]; then
        ssh -n -o BatchMode=yes "${HOST}" \
            "nohup /tmp/memctn_aggr -X -a ${cpus} -m ${mode} -A ${bytes} -t 600000 > /tmp/memctn_aggr.out 2>&1 &"
        sleep 2
    fi
    K3_MODELS=${models} "${here}/run_schedule_on_k3.sh" "${sched}" "${R}/${name}" MB_XPURT_DYNAMIC=0 \
        > "${R}/${name}.log" 2>&1 || echo "  FAILED ${name}"
    if [[ -n ${cpus} ]]; then
        # -x: match the process name only; a -f pattern would also match this ssh command's own shell
        ssh -n -o BatchMode=yes "${HOST}" "pkill -TERM -x memctn_aggr; sleep 1; cat /tmp/memctn_aggr.out" \
            > "${R}/${name}/aggr.out"
        python3 - "${R}/${name}" "${cpus}" "${mode}" "${bytes}" <<'PY'
import json, sys
d, cpus, mode, nbytes = sys.argv[1], [int(c) for c in sys.argv[2].split(",")], sys.argv[3], int(sys.argv[4])
line = [l for l in open(d + "/aggr.out") if l.startswith("{")][-1]
bw = json.loads(line)["aggr_bytes_per_ns_mean"]
rd = bw if mode == "read" else (bw / 2 if mode == "copy" else 0.0)
wr = bw if mode == "write" else (bw / 2 if mode == "copy" else 0.0)
json.dump([{"cpus": cpus, "read_gbps": rd, "write_gbps": wr, "mode": mode, "bytes": nbytes,
            "l2_resident": nbytes <= 1 << 20}], open(d + "/aggressors.json", "w"))
print(f"   {len(cpus)} aggressors x {bw:.2f} GB/s")
PY
    fi
}
D=schedules/scheduled_k3memc_dronet_only_greedy_profiled.json      # harts 0, 1 (X100 L2 0), 8 (A100 L2 2)
Y=schedules/scheduled_k3memc_yolo_only_greedy_profiled.json        # harts 0, 1, 8-12
run dronet_base_run1 $D dronet
run dronet_sameL2X_read $D dronet 2,3
run dronet_otherL2X_read $D dronet 4,5,6,7
run dronet_A12to15_read $D dronet 12,13,14,15
run dronet_base_run2 $D dronet
run dronet_sameL2A_read $D dronet 9,10,11
run dronet_all_read $D dronet 2,3,4,5,6,7,9,10,11,12,13,14,15
run dronet_l2res $D dronet 2,3,9,10,11 read 262144
run dronet_A12to15_write $D dronet 12,13,14,15 write
run dronet_base_run3 $D dronet
run yolo_base_run1 $Y yolov8_nano
run yolo_sameL2X_read $Y yolov8_nano 2,3
run yolo_otherL2X_read $Y yolov8_nano 4,5,6,7
run yolo_A13to15_read $Y yolov8_nano 13,14,15
run yolo_base_run2 $Y yolov8_nano
run yolo_all_read $Y yolov8_nano 2,3,4,5,6,7,13,14,15
run yolo_l2res $Y yolov8_nano 2,3,13,14,15 read 262144
run yolo_base_run3 $Y yolov8_nano
ssh -n -o BatchMode=yes "${HOST}" rm -f /tmp/memctn_aggr /tmp/memctn_aggr.out
echo "[$(date +%T)] done: ${R}"
