#!/bin/bash
# host: bil_submit.sh TAG TABLE MODEL KEEPWARM_MS [GMPC_P] : queue one board-in-the-loop session (arbiter job id on stdout)
W=${XPURT_STUDY_ROOT:-$HOME/xpurt_studies}/vq_integ; T=$1; J=$W/batch/bil_$T.sh
{ echo '#!/bin/bash'; printf 'export BIL_SOCK=%q BIL_TABLE=%q BIL_MODEL=%q BIL_KW=%q BIL_P=%q BIL_TAG=%q BIL_BIN=%q BIL_MODELS=%q\n' $W/sock/bil.sock "$2" "$3" "$4" "${5:-}" "$T" "${BIL_BIN:-xw_interp_vqa9_b}" "${BIL_MODELS:-bil.models}"
  echo "exec bash $W/scripts/bil_session.sh"; } > $J
chmod a+r $J
ARBITER_AGENT=vq-integ ${ARBITER:-arbiter} submit qcom -t ${BIL_TIMEOUT:-1800} -p 2 --title bil_$T --json -f $J | python3 -c 'import sys,json; print(json.load(sys.stdin)["id"])'
