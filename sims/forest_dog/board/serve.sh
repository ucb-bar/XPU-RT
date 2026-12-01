#!/bin/bash
# serve.sh (inside an arbiter job, queued by submit_serve.sh): hold the qcom board for one board-in-the-loop session.
# Stages the contexts, rebuilds vqserve on the board when vqserve.cpp changed, then relays ONE connection on the unix
# socket $VQ_SOCK (mode 666) to vqserve over $ARBITER_SSH. The job ends when the client disconnects.
set -e
H=$(cd "$(dirname "$0")" && pwd)
: ${ARBITER_SSH:?run inside an arbiter job} ${VQ_SOCK:?} ${VQ_REMOTE:?} ${VQ_REMOTE_QNN_INC:?}
bash $H/stage_ctx.sh
S=$(sha256sum $H/vqserve.cpp | cut -c1-16)
if [ "$($ARBITER_SSH "cat $VQ_REMOTE/vqserve.sha 2>/dev/null")" != "$S" ]; then
  $ARBITER_SSH "cat > $VQ_REMOTE/vqserve.cpp" < $H/vqserve.cpp
  $ARBITER_SSH "cd $VQ_REMOTE && g++ -O2 -std=c++17 -I$VQ_REMOTE_QNN_INC -o vqserve vqserve.cpp -ldl -lpthread && echo $S > vqserve.sha && echo built vqserve $S"
fi
rm -f $VQ_SOCK
echo "SERVING on $VQ_SOCK $(date -Is)"
socat UNIX-LISTEN:$VQ_SOCK,mode=666 EXEC:$H/vqserve_remote.sh
rm -f $VQ_SOCK
echo "SESSION ENDED $(date -Is)"
