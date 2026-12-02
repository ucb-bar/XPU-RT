#!/bin/bash
# serve_mm.sh (inside an arbiter k3 job, queued by submit_serve_mm.sh): the XPU-RT-scheduled K3 session. Stages the
# walker files, then relays ONE connection on $K3_SOCK to `k3ir mm --serve` (each request group = one epoch of the
# XPU-RT walker table $K3_TABLE).
set -e
H=$(cd "$(dirname "$0")" && pwd)
: ${ARBITER_SSH:?run inside an arbiter job} ${K3_SOCK:?} ${K3_REMOTE:?} ${K3_DATA:?} ${K3IR_BIN:?} ${K3_TABLE:?}
bash $H/stage_mm.sh
rm -f $K3_SOCK
echo "SERVING on $K3_SOCK $(date -Is)"
socat UNIX-LISTEN:$K3_SOCK,mode=666 EXEC:$H/${K3_SERVE_SCRIPT:-k3mmserve_remote.sh}
rm -f $K3_SOCK
echo "SESSION ENDED $(date -Is)"
