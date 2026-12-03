#!/bin/bash
# garden: mkjob.sh TAG < BATCH : WRITE one qcom board job (no submit): $W/batch/TAG.batch (runs on the board via
# $ARBITER_SSH 'bash -s' in $D = /home/arduino/dima_vq_rt_gantt, /home/arduino/vq/env.sh sourced) and $W/batch/TAG.sh (the
# arbiter job). Optional garden-side tar steps: PUT="dir ..." (tar'd into $D before the batch), GET="relpath ..." (tar'd
# back from $D into $W/xfer/TAG.tar). Submit later with sub.sh TAG (separate command).
export PATH=/usr/bin:/bin
W=/scratch2/dima/vq_rt_gantt; TAG=$1; B=$W/batch/$TAG.batch; J=$W/batch/$TAG.sh; D=/home/arduino/dima_vq_rt_gantt
[ -e $J ] && { echo "mkjob: $J exists (use a new tag)"; exit 2; }
{ echo 'A=$(df --output=avail -k / | tail -1); [ "$A" -lt 2097152 ] && { echo "BOARD_DISK_LOW avail_kB=$A (< 2 GB): job refused"; exit 98; }'
  echo "mkdir -p $D; cd $D && source /home/arduino/vq/env.sh >/dev/null 2>&1; echo START \$(date -Is) load=\$(cut -d' ' -f1-3 /proc/loadavg)"
  echo "D=$D; D1=/home/arduino/dima_vq_integ; D2=/home/arduino/dima_vq_integ2; export PATH=/usr/local/bin:/usr/bin:/bin OCL_ICD_VENDORS=/etc/OpenCL/vendors/adrenocl.icd"; cat; } > $B
{ echo '#!/bin/bash'; echo 'set -o pipefail'
  for p in $PUT; do echo "tar -C $(dirname $p) -chf - $(basename $p) | \$ARBITER_SSH 'mkdir -p $D && tar -C $D -xf -' || exit 1"; done
  # QWEN=1: the parser plans go into the board's tmpfs in the SAME ssh session that runs the batch (logind RemoveIPC drops
  # them when the user's last session ends; the board disk has no room above the 2 GB guard)
  echo "\$ARBITER_SSH 'mkdir -p $D/jobs && cat > $D/jobs/$TAG.sh' < $B || exit 1"
  if [ "${QWEN:-0}" = 1 ]; then
    echo "tar -C $W/up -chf - qwen | \$ARBITER_SSH 'mkdir -p /dev/shm/dima_vq_rt_gantt && tar -C /dev/shm/dima_vq_rt_gantt -xf - && bash $D/jobs/$TAG.sh'; rc=\$?"
  else
    echo "\$ARBITER_SSH 'bash $D/jobs/$TAG.sh'; rc=\$?"
  fi
  [ -n "$GET" ] && echo "umask 000; \$ARBITER_SSH 'cd $D && tar -cf - $GET' > $W/xfer/$TAG.tar"
  echo 'exit $rc'; } > $J
chmod a+r $B $J
echo "wrote $J"
