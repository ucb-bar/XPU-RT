#!/bin/bash
# serve.sh (inside an arbiter k3 job, queued by submit_serve.sh): hold the K3 for one loco-hybrid session (copy of
# sims/forest_dog/board_k3/serve.sh). Stages gmpc_serve ($GMPC_SERVE_BIN, static riscv64) to $K3_REMOTE when its hash
# changed, then relays EVERY connection on the unix socket $GMPC_K3_SOCK (mode 666) to its own `gmpc_serve` process over
# $ARBITER_SSH (socat fork): one connection per plan server (gmpc_k3_server.py), each on the CPUs it sends (PIN op).
# With $EMAP_SERVE_BIN and $EMAP_K3_SOCK set, also stages emap_serve and relays $EMAP_K3_SOCK the same way (map_server.py
# --backend k3). Ends at the job's time limit or when $GMPC_K3_SOCK.stop appears.
set -e
H=$(cd "$(dirname "$0")" && pwd)
: ${ARBITER_SSH:?run inside an arbiter job} ${GMPC_K3_SOCK:?} ${K3_REMOTE:?} ${GMPC_SERVE_BIN:?}
stage() {   # stage BIN NAME: copy when its hash changed
  local SUM=$(sha256sum $1 | cut -c1-16)
  if [ "$($ARBITER_SSH "cat $K3_REMOTE/$2.sha 2>/dev/null")" = "$SUM" ]; then echo "board $2 up to date ($SUM)"; else
    $ARBITER_SSH "mkdir -p $K3_REMOTE && cat > $K3_REMOTE/$2 && chmod +x $K3_REMOTE/$2 && echo $SUM > $K3_REMOTE/$2.sha" < $1
    echo "staged $2 ($SUM)"; fi; }
stage $GMPC_SERVE_BIN gmpc_serve
[ -n "$EMAP_SERVE_BIN" ] && [ -n "$EMAP_K3_SOCK" ] && stage $EMAP_SERVE_BIN emap_serve
$ARBITER_SSH "nproc; cat /proc/loadavg; ls -la $K3_REMOTE/"
rm -f $GMPC_K3_SOCK $GMPC_K3_SOCK.stop
echo "SERVING on $GMPC_K3_SOCK $(date -Is)"
socat UNIX-LISTEN:$GMPC_K3_SOCK,mode=666,fork EXEC:$H/gmpc_serve_remote.sh & S=$!
E=""
if [ -n "$EMAP_SERVE_BIN" ] && [ -n "$EMAP_K3_SOCK" ]; then
  rm -f $EMAP_K3_SOCK; socat UNIX-LISTEN:$EMAP_K3_SOCK,mode=666,fork EXEC:$H/emap_serve_remote.sh & E=$!
  echo "SERVING emap on $EMAP_K3_SOCK"
fi
while kill -0 $S 2>/dev/null && [ ! -e $GMPC_K3_SOCK.stop ]; do sleep 2; done
kill $S $E 2>/dev/null || true
rm -f $GMPC_K3_SOCK $GMPC_K3_SOCK.stop ${EMAP_K3_SOCK:-}
echo "SESSION ENDED $(date -Is)"
