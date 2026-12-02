#!/bin/bash
# k3mmserve_remote.sh: started by serve_mm.sh's socat; runs the walker in serve mode on the K3 over the arbiter's ssh.
exec $ARBITER_SSH "cd $K3_REMOTE && exec ./k3ir mm --models mm/mm_models.txt --tables $K3_TABLE --serve mm/serve_spec.txt --out /tmp/sam_mmserve --pool 1"
