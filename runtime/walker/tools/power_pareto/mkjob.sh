#!/bin/bash
# garden: mkjob.sh TAG < BATCH : WRITE one qcom board job (no submit): $W/batch/TAG.batch (runs on the board in
# $D = /home/arduino/dima_power_pareto, /home/arduino/vq/env.sh sourced) and $W/batch/TAG.sh (the arbiter job).
# PUT="dir ..." tar'd from $W into $D before the batch; GET="relpath ..." tar'd back from $D into $W/xfer/TAG.tar.
# Submit later with sub.sh TAG (a separate command). (power-pareto, 2026-12-03; from vq_power_budget/mkjob.sh)
export PATH=/usr/bin:/bin
W=/scratch2/dima/power_pareto; TAG=$1; B=$W/batch/$TAG.batch; J=$W/batch/$TAG.sh; D=/home/arduino/dima_power_pareto
[ -e $J ] && { echo "mkjob: $J exists (use a new tag)"; exit 2; }
{ echo 'A=$(df --output=avail -k / | tail -1); [ "$A" -lt 2097152 ] && { echo "BOARD_DISK_LOW avail_kB=$A (< 2 GB): job refused"; exit 98; }'
  echo "mkdir -p $D; cd $D && source /home/arduino/vq/env.sh >/dev/null 2>&1; echo START \$(date -Is) load=\$(cut -d' ' -f1-3 /proc/loadavg) disk_avail_kB=\$A"
  echo "D=$D; G=/home/arduino/dima_vq_rt_gantt; WN=/home/arduino/dima_whisper_npu; CT=/home/arduino/dima_case_tables; export PATH=/usr/local/bin:/usr/bin:/bin OCL_ICD_VENDORS=/etc/OpenCL/vendors/adrenocl.icd"; cat; } > $B
{ echo '#!/bin/bash'; echo 'set -o pipefail'
  for p in $PUT; do echo "tar -C $W -chf - $p | \$ARBITER_SSH 'mkdir -p $D && tar -C $D -xf -' || exit 1"; done
  echo "\$ARBITER_SSH 'mkdir -p $D/jobs && cat > $D/jobs/$TAG.sh' < $B || exit 1"
  echo "\$ARBITER_SSH 'bash $D/jobs/$TAG.sh'; rc=\$?"
  [ -n "$GET" ] && echo "umask 000; \$ARBITER_SSH 'cd $D && tar -cf - $GET' > $W/xfer/$TAG.tar"
  echo 'exit $rc'; } > $J
chmod a+r $B $J
echo "wrote $J"
