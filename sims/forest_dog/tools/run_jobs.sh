#!/usr/bin/env bash
# run_jobs.sh JOBFILE PARALLEL ARMS RUNS
# Runs every line of JOBFILE (harness arguments; {ARMS}, {RUNS} and {DYN} (= $DYN_SPEC, forest-dynamic) are substituted)
# PARALLEL at a time.
# Needs the sims/forest_dog environment sourced (ISAAC_PY, FD_STUDENT, FD_TEACHERS, VIP_MODEL, ...).
# forest-speed: FD_FAST_STUDENT (checkpoint for arms with dog loco "fast") and FD_FAST_TS (its DDPM chain, e.g. "1,0";
# "full" = the checkpoint's own trailing schedule) are passed as --fast_student / --fast_ts when set.
#   - a job whose log already has its "[fgcl] seed" line in RUNS/jobs_done.txt is skipped (restartable);
#   - hang watchdog: a job whose "[vipcl] progress" count has not grown for 20 min (35 min before the first one)
#     gets SIGUSR1 (vipcl's faulthandler dumps every thread's Python stack into its log), a /proc + GPU snapshot, then
#     is killed by its PID; netfid: it is rerun once (a "RETRY-ONCE" line in jobs_done.txt), a second hang is final;
#   - ~/hb is touched every 60 s while jobs run (for a host idle guard, see tools/guard.sh).
set -uo pipefail
JOBS=$1; PAR=${2:-3}; ARMS=$(readlink -f "$3"); RUNS=$(readlink -f "$4")
HARNESS=${HARNESS:-$(dirname "$(readlink -f "$0")")/../harness/vipcl.py}
mkdir -p "$RUNS/logs"
( while true; do touch ~/hb; sleep 60; done ) & HB=$!
trap 'kill $HB 2>/dev/null' EXIT
export HARNESS ARMS RUNS DYN_SPEC FD_FAST_STUDENT FD_FAST_TS
one() {
  line=$(echo "$1" | sed -e "s#{ARMS}#$ARMS#g" -e "s#{RUNS}#$RUNS#g" -e "s#{DYN}#${DYN_SPEC:-}#g" -e "s#{ARMSDIR}#$(dirname "$ARMS")#g")
  tag=$(echo "$1" | md5sum | cut -c1-10)
  if grep -q " $tag .*\[fgcl\] seed" "$RUNS/jobs_done.txt" 2>/dev/null; then return; fi
  sleep $((RANDOM % 20))
  log=$RUNS/logs/job_$tag.log
  fast=()
  if [ -n "${FD_FAST_STUDENT:-}" ]; then fast=(--fast_student "$FD_FAST_STUDENT" --fast_ts "$([ "${FD_FAST_TS:-1,0}" = full ] || echo "${FD_FAST_TS:-1,0}")"); fi
  for attempt in 1 2; do
  # shellcheck disable=SC2086
  "$ISAAC_PY" "$HARNESS" --vip_model "$VIP_MODEL" --student "$FD_STUDENT" --teachers "@$FD_TEACHERS" "${fast[@]}" $line --headless >> "$log" 2>&1 &
  pid=$!; last=0; since=$(date +%s); hang=""
  while kill -0 $pid 2>/dev/null; do
    sleep 60
    n=$(grep -c '\[vipcl\] progress' "$log")
    if [ "$n" -gt "$last" ]; then last=$n; since=$(date +%s); fi
    lim=1200; [ "$last" -eq 0 ] && lim=2100
    if [ $(( $(date +%s) - since )) -gt $lim ]; then
      # netfid: diagnostics before the kill: Python stacks of every thread (vipcl registers SIGUSR1 with faulthandler;
      # works under yama ptrace_scope 1, where py-spy cannot attach), process state, GPU state
      echo "[run_jobs] HANG attempt $attempt: progress $last, $(date -u +%FT%TZ); SIGUSR1 stack dump follows" >> "$log"
      kill -USR1 $pid 2>/dev/null; sleep 10
      { echo "[run_jobs] /proc/$pid/status:"; grep -E "State|Threads|VmRSS" /proc/$pid/status; echo "[run_jobs] wchan $(cat /proc/$pid/wchan 2>/dev/null)";
        for tt in /proc/$pid/task/*; do echo "  task $(basename $tt) $(cut -d' ' -f3 $tt/stat) $(cat $tt/wchan 2>/dev/null) $(cat $tt/comm)"; done | sort -k3 | uniq -c -f2 | head -n 40;
        nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader 2>/dev/null; uptime; } >> "$log" 2>&1
      kill -9 $pid; hang="HANG(progress $last)"
    fi
  done
  [ -z "$hang" ] && break
  # netfid: re-queue a hung job once (same slot, fresh process); its jsonl gets records only at the end, so nothing to clean
  [ "$attempt" -eq 1 ] && { echo "$(date -u +%T) $tag $hang RETRY-ONCE :: $1" >> "$RUNS/jobs_done.txt"; hang=""; sleep 30; }
  done
  echo "$(date -u +%T) $tag $hang $(grep -h '\[fgcl\] seed\|Traceback\|Error:' "$log" | grep -v material_cache | head -2 | tr '\n' ' ') :: $1" >> "$RUNS/jobs_done.txt"
}
export -f one
grep -v '^\s*$' "$JOBS" | xargs -d '\n' -P "$PAR" -I{} bash -c 'one "$@"' _ {}
echo "ALLJOBSDONE $JOBS" >> "$RUNS/jobs_done.txt"
