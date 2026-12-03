#!/bin/bash
# serve.sh (inside an arbiter k3 job, queued by submit_serve.sh): hold the K3 for one loco-hybrid session (copy of
# sims/forest_dog/board_k3/serve.sh). Stages gmpc_serve ($GMPC_SERVE_BIN, static riscv64) to $K3_REMOTE when its hash
# changed, then relays EVERY connection on the unix socket $GMPC_K3_SOCK (mode 666) to its own `gmpc_serve` process over
# $ARBITER_SSH (socat fork): one connection per plan server (gmpc_k3_server.py), each on the CPUs it sends (PIN op).
# Ends at the job's time limit or when $GMPC_K3_SOCK.stop appears.
set -e
H=$(cd "$(dirname "$0")" && pwd)
: ${ARBITER_SSH:?run inside an arbiter job} ${GMPC_K3_SOCK:?} ${K3_REMOTE:?} ${GMPC_SERVE_BIN:?}
SUM=$(sha256sum $GMPC_SERVE_BIN | cut -c1-16)
if [ "$($ARBITER_SSH "cat $K3_REMOTE/gmpc_serve.sha 2>/dev/null")" = "$SUM" ]; then echo "board gmpc_serve up to date ($SUM)"; else
  $ARBITER_SSH "mkdir -p $K3_REMOTE && cat > $K3_REMOTE/gmpc_serve && chmod +x $K3_REMOTE/gmpc_serve && echo $SUM > $K3_REMOTE/gmpc_serve.sha" < $GMPC_SERVE_BIN
  echo "staged gmpc_serve ($SUM)"; fi
$ARBITER_SSH "nproc; cat /proc/loadavg; ls -la $K3_REMOTE/gmpc_serve"
rm -f $GMPC_K3_SOCK $GMPC_K3_SOCK.stop
echo "SERVING on $GMPC_K3_SOCK $(date -Is)"
socat UNIX-LISTEN:$GMPC_K3_SOCK,mode=666,fork EXEC:$H/gmpc_serve_remote.sh & S=$!
while kill -0 $S 2>/dev/null && [ ! -e $GMPC_K3_SOCK.stop ]; do sleep 2; done
kill $S 2>/dev/null || true
rm -f $GMPC_K3_SOCK $GMPC_K3_SOCK.stop
echo "SESSION ENDED $(date -Is)"
