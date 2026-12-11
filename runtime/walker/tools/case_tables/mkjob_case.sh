#!/bin/bash
# case-tables, garden: mkjob_case.sh TAG < BATCH : WRITE one qcom board job (no submit; submit later with sub_case.sh TAG in a
# separate command). $W/jobs/TAG.batch runs on the board in $D = /home/arduino/dima_case_tables (/home/arduino/vq/env.sh
# sourced; plans of /home/arduino/dima_vq_rt_gantt, dima_whisper_npu and the other study dirs used in place, read-only);
# $W/jobs/TAG.sh is the arbiter job. PUT="relpath ..." tar'd from $W into $D first; GET="relpath ..." tar'd back into
# $W/xfer/TAG.tar. Everything under $W stays readable by the arbiter runner (user sam); xfer/ and logs/ are world-writable.
export PATH=/usr/bin:/bin
W=/scratch2/dima/case_study/tables; TAG=$1; B=$W/jobs/$TAG.batch; J=$W/jobs/$TAG.sh; D=/home/arduino/dima_case_tables
[ -e $J ] && { echo "mkjob: $J exists (use a new tag)"; exit 2; }
{ echo 'A=$(df --output=avail -k / | tail -1); [ "$A" -lt 2097152 ] && { echo "BOARD_DISK_LOW avail_kB=$A (< 2 GB): job refused"; exit 98; }'
  echo "mkdir -p $D; cd $D && source /home/arduino/vq/env.sh >/dev/null 2>&1; echo START \$(date -Is) load=\$(cut -d' ' -f1-3 /proc/loadavg) disk_avail_kB=\$A"
  echo "D=$D; G=/home/arduino/dima_vq_rt_gantt; WN=/home/arduino/dima_whisper_npu; export PATH=/usr/local/bin:/usr/bin:/bin OCL_ICD_VENDORS=/etc/OpenCL/vendors/adrenocl.icd"; cat; } > $B
{ echo '#!/bin/bash'; echo "# ARBITER JOB (qcom, case-tables $TAG)"; echo 'set -o pipefail'
  for p in $PUT; do echo "tar -C $W -chf - $p | \$ARBITER_SSH 'mkdir -p $D && tar -C $D -xf -' || exit 1"; done
  echo "\$ARBITER_SSH 'mkdir -p $D/jobs && cat > $D/jobs/$TAG.sh' < $B || exit 1"
  echo "\$ARBITER_SSH 'bash $D/jobs/$TAG.sh'; rc=\$?"
  [ -n "$GET" ] && echo "umask 000; \$ARBITER_SSH 'cd $D && tar -cf - $GET' > $W/xfer/$TAG.tar"
  echo 'exit $rc'; } > $J
chmod a+rx $B $J
echo "wrote $J"
