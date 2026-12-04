#!/bin/bash
# submit_serve.sh [TIMEOUT_S]: queue an arbiter job on k3 that runs serve.sh (one K3 board-in-the-loop session) and print
# its id. K3 counterpart of ../board/submit_serve.sh. Arbiter jobs run as another user: $K3_DATA and $K3IR_BIN must be
# world-readable. The session is up when `$ARBITER tail ID` shows "SERVING on".
set -e
H=$(cd "$(dirname "$0")" && pwd)
: ${K3_DATA:?} ${K3_SOCK:?} ${K3_REMOTE:?} ${K3IR_BIN:?}
mkdir -p $K3_DATA/jobs; J=$K3_DATA/jobs/serve_$(date +%Y%m%d_%H%M%S).sh
{ echo '#!/bin/bash'
  for v in K3_DATA K3_SOCK K3_REMOTE K3IR_BIN K3_MODELS K3_SERVE_ARGS; do [ -n "${!v}" ] && printf 'export %s=%q\n' $v "${!v}"; done
  echo "exec bash $H/serve.sh"; } > $J
chmod a+r $J
exec ${ARBITER:-arbiter} submit k3 -t ${1:-3600} --title k3loop -f $J
