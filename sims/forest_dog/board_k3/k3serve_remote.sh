#!/bin/bash
# k3serve_remote.sh: started by serve.sh's socat for the client connection; runs `k3ir serve` on the K3 over the
# arbiter's ssh, its stdin / stdout being the socket. Default placement: the 8 A100 (AI) cores, as the profiled builds.
exec $ARBITER_SSH "cd $K3_REMOTE && exec ./k3ir serve --models ${K3_MODELS:-models.txt} ${K3_SERVE_ARGS:---cpus 8-15 --backend a100 --pool 1}"
