#!/bin/bash
# host: measurement B and the wake-up sweeps, one arbiter job each. spec = NAME:SCRIPT:ARGS (ARGS comma-separated)
W=${XPURT_STUDY_ROOT:-$HOME/xpurt_studies}/vq_concurrent; cd $W
for spec in "$@"; do
  N=${spec%%:*}; r=${spec#*:}; sc=${r%%:*}; args=${r#*:}; args=${args//,/ }
  [ -f logs/$N.log ] && grep -q 'ok exit=0' logs/$N.log && { echo "skip $N"; continue; }
  VQ_TIMEOUT=420 scripts/arbx.sh $N bash $W/scripts/$sc.sh $N $args 2>&1 | tail -1
  grep -E '^RESULT|GMPC |GMPCSTAT|rror|WATCHDOG|rc=' logs/$N.log | head -12
done
