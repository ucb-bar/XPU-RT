#!/bin/bash
# vqserve_remote.sh: started by serve.sh's socat for the client connection; runs vqserve on the board over the
# arbiter's ssh, its stdin / stdout being the socket.
exec $ARBITER_SSH "cd $VQ_REMOTE && source $VQ_REMOTE_ENV && exec ./vqserve clip=ctx/clip.bin da2=ctx/da2.bin vipl=ctx/vipl.bin yolo=ctx/yolo.bin"
