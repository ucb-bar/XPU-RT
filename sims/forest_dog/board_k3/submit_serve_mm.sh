#!/bin/bash
# submit_serve_mm.sh [TIMEOUT_S]: queue the XPU-RT-scheduled K3 session (serve_mm.sh) on the arbiter; print its id.
# K3_TABLE: the walker table, relative to the board directory (e.g. mm/table_450.txt).
set -e
H=$(cd "$(dirname "$0")" && pwd)
: ${K3_DATA:?} ${K3_SOCK:?} ${K3_REMOTE:?} ${K3IR_BIN:?} ${K3_TABLE:?}
mkdir -p $K3_DATA/jobs; J=$K3_DATA/jobs/serve_mm_$(date +%Y%m%d_%H%M%S).sh
{ echo '#!/bin/bash'
  for v in K3_DATA K3_SOCK K3_REMOTE K3IR_BIN K3_TABLE K3_SERVE_SCRIPT K3_MODELS K3_SPEC K3_FIFO K3_SHED; do printf 'export %s=%q\n' $v "${!v}"; done
  echo "exec bash $H/serve_mm.sh"; } > $J
chmod a+r $J
exec ${ARBITER:-arbiter} submit k3 -t ${1:-3600} --title k3mmloop -f $J
