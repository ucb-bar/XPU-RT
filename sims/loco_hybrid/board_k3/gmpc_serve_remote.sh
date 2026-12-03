#!/bin/bash
# gmpc_serve_remote.sh: started by serve.sh's socat per client connection; runs gmpc_serve on the K3 over the arbiter's
# ssh, its stdin / stdout being the socket; its stderr (open lines, k3_place failures) goes to the job log.
exec $ARBITER_SSH "cd $K3_REMOTE && exec ./gmpc_serve"
