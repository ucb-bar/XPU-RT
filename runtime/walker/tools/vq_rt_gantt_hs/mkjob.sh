#!/bin/bash
# garden: mkjob.sh TAG < BATCH : WRITE one qcom board job (no submit): $W/batch/TAG.batch (runs on the board in
# $DH = /home/arduino/dima_vq_rt_gantt/hs, /home/arduino/vq/env.sh sourced) and $W/batch/TAG.sh (the arbiter job).
# Optional garden-side tar steps: PUT="dir ..." (tar'd into $DH before the batch), GET="relpath ..." (tar'd back from $DH
# into $W/xfer/TAG.tar). Submit later with sub.sh TAG (a separate command).
export PATH=/usr/bin:/bin
W=/scratch2/dima/vq_rt_gantt/hs; TAG=$1; B=$W/batch/$TAG.batch; J=$W/batch/$TAG.sh; D=/home/arduino/dima_vq_rt_gantt; DH=$D/hs
[ -e $J ] && { echo "mkjob: $J exists (use a new tag)"; exit 2; }
{ echo 'A=$(df --output=avail -k / | tail -1); [ "$A" -lt 2097152 ] && { echo "BOARD_DISK_LOW avail_kB=$A (< 2 GB): job refused"; exit 98; }'
  echo "mkdir -p $DH; cd $DH && source /home/arduino/vq/env.sh >/dev/null 2>&1; echo START \$(date -Is) load=\$(cut -d' ' -f1-3 /proc/loadavg) disk_avail_kB=\$A"
  echo "D=$D; DH=$DH; D1=/home/arduino/dima_vq_integ; LVD=/home/arduino/dima_loco_vision; export PATH=/usr/local/bin:/usr/bin:/bin OCL_ICD_VENDORS=/etc/OpenCL/vendors/adrenocl.icd"; cat; } > $B
{ echo '#!/bin/bash'; echo 'set -o pipefail'
  for p in $PUT; do echo "tar -C $(dirname $p) -chf - $(basename $p) | \$ARBITER_SSH 'mkdir -p $DH && tar -C $DH -xf -' || exit 1"; done
  echo "\$ARBITER_SSH 'mkdir -p $DH/jobs && cat > $DH/jobs/$TAG.sh' < $B || exit 1"
  echo "\$ARBITER_SSH 'bash $DH/jobs/$TAG.sh'; rc=\$?"
  [ -n "$GET" ] && echo "umask 000; \$ARBITER_SSH 'cd $DH && tar -cf - $GET' > $W/xfer/$TAG.tar"
  echo 'exit $rc'; } > $J
chmod a+r $B $J
echo "wrote $J"
