#!/bin/bash
# host: brun.sh TAG <<'X' ... X : one board batch (stdin) as ONE arbiter job, run via $ARBITER_SSH 'bash -s' in
# /home/arduino/xpurt_vq_conc ($D) with /home/arduino/vq/env.sh sourced. Optional host-side tar steps:
#   PUT="localdir1 ..." (tar'd into $D before the batch), GET="relpath ..." (tar'd back from $D into $W/xfer/TAG.tar)
export PATH=/usr/bin:/bin
W=${XPURT_STUDY_ROOT:-$HOME/xpurt_studies}/vq_concurrent; TAG=$1; B=$W/batch/$TAG.batch; J=$W/batch/$TAG.sh; D=/home/arduino/xpurt_vq_conc
{ echo 'A=$(df --output=avail -k / | tail -1); [ "$A" -lt 2097152 ] && { echo "BOARD_DISK_LOW avail_kB=$A (< 2 GB): job refused"; exit 98; }'
  echo "mkdir -p $D; cd $D && source /home/arduino/vq/env.sh >/dev/null 2>&1; echo START \$(date -Is) load=\$(cut -d' ' -f1-3 /proc/loadavg)"
  echo "D=$D; export PATH=/usr/local/bin:/usr/bin:/bin OCL_ICD_VENDORS=/etc/OpenCL/vendors/adrenocl.icd"; cat; } > $B
{ echo '#!/bin/bash'; echo 'set -o pipefail'
  for p in $PUT; do echo "tar -C $(dirname $p) -chf - $(basename $p) | \$ARBITER_SSH 'mkdir -p $D && tar -C $D -xf -' || exit 1"; done
  echo "\$ARBITER_SSH 'bash -s' < $B; rc=\$?"
  [ -n "$GET" ] && echo "umask 000; \$ARBITER_SSH 'cd $D && tar -cf - $GET' > $W/xfer/$TAG.tar"
  echo 'exit $rc'; } > $J
chmod a+r $B $J
$W/scripts/arb.sh $TAG $J
