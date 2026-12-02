#!/bin/bash
# submit.sh [TIMEOUT_S]: queue job.sh on the qcom arbiter with the settings written into the job file.
set -e
H=$(cd "$(dirname "$0")" && pwd)
: ${VQ_OPT:?} ${VQ_OPT_REMOTE:?} ${VQ_REMOTE_ENV:?}
chmod -R a+rX $H; chmod a+x $H/.. $H/../.. $H/../../.. $H/../../../..
F=$VQ_OPT/job_$(date +%Y%m%d_%H%M%S).sh
{ echo '#!/bin/bash'; for v in VQ_OPT VQ_OPT_REMOTE VQ_REMOTE_ENV; do printf 'export %s=%q\n' $v "${!v}"; done
  echo "exec bash $H/job.sh"; } > $F
chmod a+r $F
exec ${ARBITER:-arbiter} submit qcom -t ${1:-1200} --title "forest_dog optrace" -f $F
