#!/bin/bash
# loco.sh: after plan.sh, add the diffusion policy to the kit: its context and inputs ($VQ_DLM, $VQ_DLM_WIN) in
# stage/dlm, the models file tabs/fd_loco.models (policy as a 5-step `qddpm` unit at QNN priority 200 and 100) and the
# prio200 / prio100 tables (mk_loco.py). Then: WALKER_ARMS="prio200 prio100" WALKER_MODELS=fd_loco.models submit.sh run
set -e
H=$(cd "$(dirname "$0")" && pwd)
: ${VQ_WALKER:?} ${VQ_WALKER_REMOTE:?} ${VQ_TOOLS:?} ${VQ_DLM:?} ${VQ_DLM_WIN:?}
S=$VQ_WALKER/stage; D=$VQ_WALKER_REMOTE; P=$D/dlm
mkdir -p $S/dlm; cp $VQ_DLM/ctx/dlm_fp16.bin $VQ_DLM_WIN/{win_5.bin,sched_5.bin,temb.bin} $S/dlm/
{ cat $S/tabs/fd.models
  for x in "lochi 200" "loclo 100"; do set -- $x
    echo "model $1@H qddpm htp $2 $P/dlm_fp16.bin $P/win_5.bin $P/sched_5.bin $P/temb.bin"; done; } > $S/tabs/fd_loco.models
python3 $H/mk_loco.py $VQ_WALKER
chmod -R a+rX $S
