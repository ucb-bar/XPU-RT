#!/bin/bash
# submit_serve.sh [TIMEOUT_S]: queue an arbiter job on qcom that runs serve.sh (one board-in-the-loop session) and
# print its id. Arbiter jobs run as another user, so the settings are written into the job file, and this directory
# and $VQ_DATA/models must be world-readable. The session is up when `$ARBITER tail ID` shows "SERVING on".
set -e
H=$(cd "$(dirname "$0")" && pwd)
: ${VQ_DATA:?} ${VQ_SOCK:?} ${VQ_REMOTE:?} ${VQ_REMOTE_ENV:?} ${VQ_REMOTE_QNN_INC:?}
mkdir -p $VQ_DATA/jobs; J=$VQ_DATA/jobs/serve_$(date +%Y%m%d_%H%M%S).sh
{ echo '#!/bin/bash'
  for v in VQ_DATA VQ_SOCK VQ_REMOTE VQ_REMOTE_ENV VQ_REMOTE_QNN_INC VQ_CTX; do [ -n "${!v}" ] && printf 'export %s=%q\n' $v "${!v}"; done
  echo "exec bash $H/serve.sh"; } > $J
chmod a+r $J
exec ${ARBITER:-arbiter} submit qcom -t ${1:-3600} --title vqloop -f $J
