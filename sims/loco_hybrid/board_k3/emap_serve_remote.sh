#!/bin/bash
# emap_serve_remote.sh: started by serve.sh's socat per map-server connection; emap_serve on the K3 over the arbiter's ssh.
exec $ARBITER_SSH "cd $K3_REMOTE && exec ./emap_serve"
