#!/usr/bin/env bash
# Board runs of the K3 navigation stacks on the k3ir mm walker: stacks A (loco = DiffuseLoco student, ViPlanner,
# CLIPSeg) and C2 (ViPlanner, CLIPSeg, DA-V2, loco), declared and reduced rates.
#
#   run_k3mm_stacks.sh <out_dir> [REPEATS]
#
# Uses the board kit in data/k3mm_board/: the k3ir_mm walker (k3_mmkopt build, ModelBlaster harness_k3ir), the
# model blobs, models.txt, idle.sh and the walker tables (tabs/). Tables are converted and traces analyzed with
# ModelBlaster's harness_k3ir/mm_tools.py (MODELBLASTER_ROOT, default ../ModelBlaster next to XPU-RT).
#   d_<S>_int.txt      the contention-aware fixed-point schedule of data/k3_mmkopt (reference)
#   k_<S>_<solver>.txt the solver schedules of the K3 stacks comparison (scripts/memctn_solver_compare.sh),
#                      converted with `mm_tools.py table SCHED SPEC data/k3_mmkopt/groups.json --nodes ...`
# Each run: --shed 1 --fifo 0 (no real-time scheduling, so no root needed), 32 hyperperiods, 2 warm-up.
# Locks: the host + board locks of k3_board_lock.sh, plus an optional extra host queue (K3_EXTRA_QUEUE, a file to
# flock for the whole campaign); every run waits for idle.sh (every CPU < 15 % over 2 s).
# K3MM_TABS=<dir> takes the tables from another directory (default the kit's tabs/), and K3MM_TABLES="t1 t2 ..."
# runs exactly those tables (names without .txt) instead of the default per-stack list.
# Results: <out_dir>/res/<table>_<rep>.json (mm_tools.py analyze: per node jobs, late, dropped, miss_or_drop_pct,
# response p50 / p99).
set -uo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
X="$(cd "${here}/../.." && pwd)"; KIT="${X}/data/k3mm_board"
B="$(realpath -m "${1:?usage: run_k3mm_stacks.sh <out_dir> [REPEATS]}")"; REPS="${2:-2}"
HOST="${MODELBLASTER_K3_HOST:-k3}"; RD="${K3MM_REMOTE_DIR:-/home/sudospace/xpurt_k3mm}"
MMT="$(realpath "${MODELBLASTER_ROOT:-${X}/../ModelBlaster}")/harness_k3ir/mm_tools.py"
[[ -f "${MMT}" ]] || { echo "no ${MMT}: set MODELBLASTER_ROOT" >&2; exit 2; }
TABS="$(realpath "${K3MM_TABS:-${KIT}/tabs}")"
mkdir -p "${B}/res" "${B}/raw"
if [[ -n "${K3_EXTRA_QUEUE:-}" ]]; then exec 7<"${K3_EXTRA_QUEUE}"; flock 7; fi
# shellcheck source=k3_board_lock.sh
source "${here}/k3_board_lock.sh"
until k3_lock_acquire 2>/dev/null; do sleep 30; done
ssh -n -o BatchMode=yes "${HOST}" "mkdir -p ${RD}/out ${RD}/logs"
rsync -a "${KIT}/bin/k3ir_mm" "${KIT}/idle.sh" "${KIT}/models.txt" \
      "${KIT}/dlm" "${KIT}/vipl" "${KIT}/clip" "${KIT}/da2" "${HOST}:${RD}/"
rsync -a "${TABS}/" "${HOST}:${RD}/tabs/"
tables() {
  if [[ -n "${K3MM_TABLES:-}" ]]; then echo "${K3MM_TABLES}"; return; fi
  for S in Ad C2d Ar C2r; do
    echo d_${S}_int k_${S}_greedy k_${S}_heft_edf k_${S}_heft_edf_memctn k_${S}_cpsat k_${S}_cpsat_warmbest k_${S}_auto_price
  done
}
for rep in $(seq 1 "${REPS}"); do
    for t in $(tables); do
      [[ -f "${TABS}/${t}.txt" ]] || continue
      n=${t}_${rep}
      [[ -s "${B}/res/${n}.json" ]] && continue
      ok=0
      for _ in $(seq 20); do
        ssh -n -o BatchMode=yes "${HOST}" "cd ${RD} && ./idle.sh" > "${B}/raw/${n}.idle" 2>&1 && { ok=1; break; }
        sleep 15
      done
      [[ ${ok} == 1 ]] || { echo "  ${n} SKIPPED: board busy"; continue; }
      ssh -n -o BatchMode=yes "${HOST}" "cd ${RD} && rm -f out/${n}.* && timeout -s KILL 150 ./k3ir_mm mm \
          --models models.txt --tables tabs/${t}.txt --out out/${n} --shed 1 --fifo 0 > logs/${n}.out 2>&1"
      mkdir -p "${B}/raw/${n}"
      rsync -a "${HOST}:${RD}/out/${n}.*" "${HOST}:${RD}/logs/${n}.out" "${B}/raw/${n}/" 2>/dev/null
      tr=$(ls "${B}/raw/${n}/${n}"*.csv 2>/dev/null | head -1)
      st=$(ls "${B}/raw/${n}/" | grep -E "^${n}\.[0-9]+$" | head -1)
      if [[ -n ${tr} ]] && python3 "${MMT}" analyze "${tr}" "${TABS}/${t}.txt" \
            ${st:+--stat "${B}/raw/${n}/${st}"} --json "${B}/res/${n}.json" > /dev/null 2>&1; then
        python3 -c "import json,sys; d=json.load(open(sys.argv[1]))['nodes']; print('  '+sys.argv[2]+': '+'  '.join(f\"{k} {v['miss_or_drop_pct']}%\" for k,v in d.items()))" "${B}/res/${n}.json" "${n}"
      else
        echo "  ${n} FAILED: $(tail -2 "${B}/raw/${n}/${n}.out" 2>/dev/null)"
      fi
    done
done
ssh -n -o BatchMode=yes "${HOST}" "rm -rf ${RD}"
echo "[$(date +%T)] done: ${B}"
