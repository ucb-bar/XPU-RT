#!/bin/bash
# serve.sh (inside an arbiter k3 job, queued by submit_serve.sh): hold the K3 for one board-in-the-loop session.
# Stages the k3ir binary and the model directory ($K3_DATA: models.txt + plans) to $K3_REMOTE when their MANIFEST
# changed, then relays ONE connection on the unix socket $K3_SOCK (mode 666) to `k3ir serve` over $ARBITER_SSH.
set -e
H=$(cd "$(dirname "$0")" && pwd)
: ${ARBITER_SSH:?run inside an arbiter job} ${K3_SOCK:?} ${K3_REMOTE:?} ${K3_DATA:?} ${K3IR_BIN:?}
bash $H/stage.sh
rm -f $K3_SOCK
echo "SERVING on $K3_SOCK $(date -Is)"
socat UNIX-LISTEN:$K3_SOCK,mode=666 EXEC:$H/k3serve_remote.sh
rm -f $K3_SOCK
echo "SESSION ENDED $(date -Is)"
