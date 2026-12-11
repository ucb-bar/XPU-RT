#!/bin/bash
# walker_remote.sh: started by serve_walker.sh's socat for the session's connection; the XPU-RT walker's periodic lockstep
# serve with the loco mode tables on the K3 (stdin / stdout = the socket, stderr kept on the board). Not SCHED_FIFO.
exec $ARBITER_SSH "cd $K3_REMOTE && exec ./mb-interp mm --pool 1 --fuse-rowq --attn 1 --models ${WALKER_MODELS:-wtabs/serve/models.txt} --tables $WALKER_TABLES --mode-epochs ${WALKER_EPOCHS:-8000} --mode-latch-us 0 --shed ${WALKER_SHED:-1} --serve-periodic ${WALKER_SPEC:-wtabs/serve/serve_spec.txt} --window-ms 20 --out out/$WALKER_TAG 2> out/$WALKER_TAG.err"
