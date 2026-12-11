#!/bin/bash
# submit_serve.sh [TIMEOUT_S]: queue an arbiter job on k3 that runs serve.sh (one loco-hybrid K3 session) and print its
# id (copy of sims/forest_dog/board_k3/submit_serve.sh). Arbiter jobs run as another user: $GMPC_SERVE_BIN and the job
# file must be world-readable. The session is up when `$ARBITER tail ID` shows "SERVING on"; touch $GMPC_K3_SOCK.stop
# to end it early.
set -e
H=$(cd "$(dirname "$0")" && pwd)
: ${GMPC_K3_SOCK:?} ${K3_REMOTE:?} ${GMPC_SERVE_BIN:?} ${OUT:?}
mkdir -p $OUT/jobs; J=$OUT/jobs/serve_$(date +%Y%m%d_%H%M%S).sh
{ echo '#!/bin/bash'
  for v in GMPC_K3_SOCK K3_REMOTE GMPC_SERVE_BIN EMAP_SERVE_BIN EMAP_K3_SOCK; do [ -n "${!v}" ] && printf 'export %s=%q\n' $v "${!v}" || true; done
  echo "exec bash $H/serve.sh"; } > $J
chmod a+r $J $GMPC_SERVE_BIN ${EMAP_SERVE_BIN:-}
exec ${ARBITER:-arbiter} submit k3 -t ${1:-3600} --title k3loco -f $J
