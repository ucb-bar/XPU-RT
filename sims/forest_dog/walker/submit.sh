#!/bin/bash
# submit.sh prof|run [TIMEOUT_S]: queue job_<prof|run>.sh on the qcom arbiter and print its id. Arbiter jobs run as
# another user, so the settings are written into the job file. Wait with `$ARBITER wait ID`.
set -e
H=$(cd "$(dirname "$0")" && pwd); J=$1
: ${VQ_WALKER:?} ${VQ_WALKER_REMOTE:?} ${VQ_REMOTE:?} ${VQ_REMOTE_ENV:?} ${VQ_REMOTE_QNN_INC:?}
mkdir -p $VQ_WALKER/jobs $VQ_WALKER/out; chmod a+rwx $VQ_WALKER/out
chmod -R a+rX $H; chmod a+x $H/.. $H/../.. $H/../../..   # the job user reads these scripts
F=$VQ_WALKER/jobs/${J}_$(date +%Y%m%d_%H%M%S).sh
{ echo '#!/bin/bash'
  for v in VQ_WALKER VQ_WALKER_REMOTE VQ_REMOTE VQ_REMOTE_ENV VQ_REMOTE_QNN_INC WALKER_ARMS WALKER_REPS WALKER_MODELS WALKER_PROXY; do
    [ -n "${!v}" ] && printf 'export %s=%q\n' $v "${!v}"; done
  echo "exec bash $H/job_$J.sh"; } > $F
chmod a+r $F
exec ${ARBITER:-arbiter} submit qcom -t ${2:-1500} --title "forest_dog walker $J" -f $F
