#!/bin/bash
# A16 K1 session through Sam's arbiter (Dima: use it going forward). Host side here, board side as arbiter jobs:
#   host: (CP-SAT solve + static builds already done by build_cpsat.sh) -> NO_BOARD=1 link_ros_from_cpsat.sh / build_tuned.sh
#   job : arb_job_prep.sh (stage + board-side ROS links)       -- 1 job
#   jobs: arb_job_run.sh, ONE run per job, 5 blocks x arms in rotated order, submitted in order (FIFO within prio)
#   job : arb_job_clean.sh
# A run lost to infrastructure (busy board exit 3, fetch failure, no trace) is repeated once at the end.
#   arb_session.sh <family> <config>         (PFX/STAGE/GEN/TUNED from the caller's env)
set -uo pipefail
source /scratch2/dima/vsros_sweep/k1/env.sh
export ARBITER_AGENT=claude-k1
A=/scratch2/sam/arbiter/bin/arbiter
FAM=$1; CFG=$2; CELL=${PFX:-k1v}_${FAM}_${CFG}; NB=${NB:-5}
SPEC=$XPURT_ROOT/data/toplevel/vsros_k1/networks_$CELL.json
B=$VS/bins/$CELL; O=$VS/runs_static/$CELL; RJ=$VS/results/runs_static.jsonl; mkdir -p $O $VS/arb
[ -x $B/xpurtcp_$CELL ] || { echo "$CELL NOT_BUILT"; exit 1; }
NO_BOARD=1 $VS/scripts/link_ros_from_cpsat.sh $FAM $CFG || exit 1
NO_BOARD=1 $VS/scripts/build_tuned.sh $FAM $CFG || exit 1
ARMS="cpsat rosdef rostuned"; [ -x $B/xpurtcpl_$CELL ] && ARMS="cpsat cpsatl rosdef rostuned"
echo "default: $($PY $VS/scripts/ros_nets.py $SPEC --default)" > $O/ros_nets.txt; echo "tuned: $(cat $B/tuned_nets.txt)" >> $O/ros_nets.txt; echo "arms: $ARMS" >> $O/ros_nets.txt
waitjob() {  # id -> echoes exit code of the job
  local rc
  while :; do $A wait $1 > /dev/null 2>&1; rc=$?; [ $rc = 75 ] || break; done
  $A show $1 --json | $PY -c 'import json,sys; d=json.load(sys.stdin); print(d.get("exit", 99), d.get("reason"))'
}
sub() {  # title timeout cmd... -> id
  $A submit k1 --json --title "$1" -t $2 -- "${@:3}" | $PY -c 'import json,sys; print(json.load(sys.stdin)["id"])'
}
cd $VS/arb
id=$(sub "vsros K1 $CELL prep" 1800 bash $VS/scripts/arb_job_prep.sh $CELL); r=$(waitjob $id); echo "$CELL prep job $id: $r"
[ "${r%% *}" = 0 ] || { echo "$CELL PREP_FAILED"; exit 1; }
TMO=600; case $FAM in bimodal) TMO=1500;; esac
# Golden gate (before any timed run): one untimed run each of the XPU-RT static binary and the tuned ROS 2 binary
# (the default ROS 2 binary links the XPU-RT build's objects); any network with max_abs_err != 0 stops the session,
# (fp32 networks: max_abs_err <= 1e-5 passes, the A13a check), except a declared known mismatch (KNOWN_MISMATCH, e.g. fastdepth per-tensor golden off by 2, A14/A25 noted).
for ga in cpsat rostuned; do
  id=$(sub "vsros K1 $CELL gate $ga" $TMO bash $VS/scripts/arb_job_run.sh $CELL $ga gate $O/${ga}_gate.txt); r=$(waitjob $id)
  g=$($PY $VS/scripts/parse_run.py $SPEC $ga $O/${ga}_gate.txt gate $CELL 2>/dev/null || echo '{"ok": false}')
  bad=$(echo "$g" | KM="${KNOWN_MISMATCH:-}" $PY -c 'import json,os,sys; d=json.load(sys.stdin); km=set(os.environ["KM"].split(",")) - {""}
print("not-ok" if not d.get("ok") else ",".join(f"{k}={v}" for k, v in d.get("max_abs_err", {}).items() if v != 0 and not (isinstance(v, float) and 0 <= v <= 1e-5) and k not in km))')
  echo "$CELL gate $ga job $id: ${r} verify_bad=[${bad}]"
  [ -z "$bad" ] || { echo "$CELL GOLDEN_GATE_FAILED ($ga: $bad)"; id=$(sub "vsros K1 $CELL clean" 300 bash $VS/scripts/arb_job_clean.sh $CELL); waitjob $id > /dev/null; exit 5; }
done
read -ra AA <<< "$ARMS"; NA=${#AA[@]}
declare -a IDS ARM BT
for b in $(seq 1 $NB); do for k in $(seq 0 $((NA - 1))); do
  a=${AA[$(( (k + b - 1) % NA ))]}
  IDS+=("$(sub "vsros K1 $CELL $a b$b" $TMO bash $VS/scripts/arb_job_run.sh $CELL $a $b $O/${a}_b$b.txt)"); ARM+=("$a"); BT+=("$b")
done; done
RETRY=()
one_result() {  # id arm tag
  local r j; r=$(waitjob $1)
  j=$($PY $VS/scripts/parse_run.py $SPEC $2 $O/${2}_b$3.txt $3 $CELL 2>/dev/null || echo '{"ok": false}')
  [ "${r%% *}" = 0 ] && echo "$j" | grep -q '"ok": true' && { echo "$j" >> $RJ; echo "  $CELL b$3 $2 job $1 $(echo "$j" | $PY -c 'import json,sys;d=json.load(sys.stdin);print("A=%.3f ms"%d["A_ms"], d.get("misses",""))')"; return 0; }
  echo "  $CELL b$3 $2 job $1 LOST ($r)"; return 1
}
for i in "${!IDS[@]}"; do one_result ${IDS[$i]} ${ARM[$i]} ${BT[$i]} || RETRY+=("${ARM[$i]}:${BT[$i]}"); done
for x in "${RETRY[@]:-}"; do [ -z "$x" ] && continue; a=${x%%:*}; b=${x##*:}
  id=$(sub "vsros K1 $CELL $a b${b}r" $TMO bash $VS/scripts/arb_job_run.sh $CELL $a ${b}r $O/${a}_b${b}r.txt); one_result $id $a ${b}r || true; done
id=$(sub "vsros K1 $CELL clean" 300 bash $VS/scripts/arb_job_clean.sh $CELL); waitjob $id > /dev/null
echo "$CELL SESSION_DONE"
