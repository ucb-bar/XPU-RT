#!/usr/bin/env bash
# run_when_free.sh MIN_FREE_MIB CMD...: wait until the GPU has MIN_FREE_MIB free (checked every 60 s, two checks in a
# row), then run CMD. Garden's one GPU is shared; this keeps an Isaac job from starting into another user's job.
MIN=$1; shift
ok=0
while [ $ok -lt 2 ]; do
  free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
  if [ "$free" -ge "$MIN" ]; then ok=$((ok + 1)); else ok=0; fi
  [ $ok -lt 2 ] && sleep 60
done
echo "$(date -u +%FT%TZ) GPU free ${free} MiB, starting" >&2
exec "$@"
