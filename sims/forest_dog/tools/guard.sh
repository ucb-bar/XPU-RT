#!/usr/bin/env bash
# guard.sh <idle_min>: heartbeat idle guard. Stops the host when ~/hb is older than idle_min minutes.
# ~/hb is touched by the job runner (every 60 s while it runs) and by the workstation (ssh touch).
IDLE=${1:-25}
echo "$(date -u +%FT%TZ) guard start idle ${IDLE}m" >> ~/guard.log
touch ~/hb
while true; do
  sleep 60
  age=$(( ($(date +%s) - $(stat -c %Y ~/hb)) / 60 ))
  if [ "$age" -ge "$IDLE" ]; then
    echo "$(date -u +%FT%TZ) heartbeat ${age} min old: shutdown" >> ~/guard.log
    sudo shutdown -h now
    exit 0
  fi
done
