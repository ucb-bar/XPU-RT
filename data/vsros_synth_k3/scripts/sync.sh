#!/bin/bash
source /scratch2/dima/vsros_sweep/k3_synth/scripts/sshopts.sh
# sync.sh: push board/up to /root/dima_k3_vsros_synth (file copy only); model dirs are symlinks to /root/dima_k3_mmkopt
rsync -a -e "ssh $SSHO" /scratch2/dima/vsros_sweep/k3_synth/board/up/ root@10.0.3.2:/root/dima_k3_vsros_synth/
