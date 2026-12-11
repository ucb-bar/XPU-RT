#!/bin/bash
# host: mkjob.sh TAG < BATCH : WRITE one qcom board job (no submit): $W/batch/TAG.batch (runs on the board in
# $D = /home/arduino/xpurt_cap_shed via $ARBITER_SSH 'bash -s') and $W/batch/TAG.sh (the arbiter job).
# PUT="dir ..." tar'd into $D before the batch; GET="relpath ..." tar'd back from $D into $W/xfer/TAG.tar.
# Submit later with sub.sh TAG (separate command). Adapted from the hard-smoke / vq-rt-gantt mkjob.sh.
export PATH=/usr/bin:/bin
W=${XPURT_STUDY_ROOT:-$HOME/xpurt_studies}/xpurt_cap_shed_board; TAG=$1; B=$W/batch/$TAG.batch; J=$W/batch/$TAG.sh; D=/home/arduino/xpurt_cap_shed
[ -e $J ] && { echo "mkjob: $J exists (use a new tag)"; exit 2; }
{ echo 'A=$(df --output=avail -k / | tail -1); [ "$A" -lt 2097152 ] && { echo "BOARD_DISK_LOW avail_kB=$A (< 2 GB): job refused"; exit 98; }'
  echo "mkdir -p $D; cd $D && source /home/arduino/vq/env.sh >/dev/null 2>&1; echo START \$(date -Is) load=\$(cut -d' ' -f1-3 /proc/loadavg) disk_avail_kB=\$A"
  echo "D=$D; HS=/home/arduino/xpurt_hard_smoke; G=/home/arduino/xpurt_vq_rt_gantt; D1=/home/arduino/xpurt_vq_integ; D2=/home/arduino/xpurt_vq_integ2; export PATH=/usr/local/bin:/usr/bin:/bin OCL_ICD_VENDORS=/etc/OpenCL/vendors/adrenocl.icd"; cat; } > $B
{ echo '#!/bin/bash'; echo 'set -o pipefail'
  for p in $PUT; do echo "tar -C $(dirname $p) -chf - $(basename $p) | \$ARBITER_SSH 'mkdir -p $D && tar -C $D -xf -' || exit 1"; done
  echo "\$ARBITER_SSH 'mkdir -p $D/jobs && cat > $D/jobs/$TAG.sh' < $B || exit 1"
  echo "\$ARBITER_SSH 'bash $D/jobs/$TAG.sh'; rc=\$?"
  [ -n "$GET" ] && echo "umask 000; \$ARBITER_SSH 'cd $D && tar -cf - $GET' > $W/xfer/$TAG.tar"
  echo 'exit $rc'; } > $J
chmod a+r $B $J
echo "wrote $J"
