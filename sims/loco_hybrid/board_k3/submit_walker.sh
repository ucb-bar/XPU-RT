#!/bin/bash
# submit_walker.sh TAG [TIMEOUT_S]: queue an arbiter k3 job running serve_walker.sh (one loco-hybrid walker session) and
# print its id. Env from rocky_env.sh (RD, K3_REMOTE, K3BIN = runtime/walker/build/xw_interp_k3, ARBITER) plus
# WALKER_SOCK; tables / models / spec default to $RD/wtabs/serve (sims/loco_hybrid/tools/mk_k3loco.py). The session is
# up when `$ARBITER tail ID` shows "SERVING on"; it ends when the client closes the socket.
set -e
H=$(cd "$(dirname "$0")" && pwd)
: ${RD:?source rocky_env.sh} ${K3_REMOTE:?} ${K3BIN:?} ${WALKER_SOCK:?}
export WALKER_TAG=$1
D=${WALKER_DIR:-wtabs/serve}
export WALKER_TABLES=${WALKER_TABLES:-$(cd $RD && ls $D/m?_*.table | tr '\n' , | sed 's/,$//')}
export WALKER_MODELS=${WALKER_MODELS:-$D/models.txt} WALKER_SPEC=${WALKER_SPEC:-$D/serve_spec.txt}
FILES="$(cd $RD && ls $D/* req/*.open.bin req/*.reqs.bin) emap/frames_106x60.bin stairs/pk_fp16.plan stairs/pk_fp16.wblob stairs/pk_fp16.cblob stairs/eval/win_2.bin stairs/eval/sched_2.bin stairs/eval/temb.bin"
if grep -q " ft3/" $RD/$WALKER_MODELS; then    # mk_k3loco --stu ft3: the ft_T3 port as the live wire student
  P=$(grep -o "ft3/pk_[a-z0-9]*" $RD/$WALKER_MODELS | head -1)
  FILES="$FILES $P.plan $P.wblob $P.cblob ft3/eval/win_2.bin ft3/eval/sched_2.bin ft3/eval/temb.bin"; fi
if grep -q " da2m/" $RD/$WALKER_MODELS; then   # --depth_model da2: Depth Anything V2 280x378 mixed (Dima's k3_fp16 plan)
  FILES="$FILES da2m/pk.plan da2m/pk.wblob da2m/pk.cblob da2m/in1.bin"; fi
chmod -R a+rX $RD/$D $H $(dirname $K3BIN) 2>/dev/null || true
mkdir -p $RD/jobs; J=$RD/jobs/${WALKER_TAG}_$(date +%Y%m%d_%H%M%S).sh
{ echo '#!/bin/bash'
  for v in RD K3_REMOTE K3BIN WALKER_SOCK WALKER_TAG WALKER_TABLES WALKER_MODELS WALKER_SPEC WALKER_EPOCHS WALKER_SHED; do [ -n "${!v}" ] && printf 'export %s=%q\n' $v "${!v}" || true; done
  printf 'exec bash %q' "$H/serve_walker.sh"; printf ' %q' $FILES; echo; } > $J
chmod a+r $J
exec ${ARBITER:-arbiter} submit k3 -t ${2:-3600} --title "k3loco $WALKER_TAG" -f $J
