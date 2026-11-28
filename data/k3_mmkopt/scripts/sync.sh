#!/bin/bash
source /scratch2/dima/k3_mmkopt/scripts/sshopts.sh
# sync.sh: push board/up to /root/dima_k3_mmkopt (no lock needed: file copy only)
rsync -a -e "ssh $SSHO" /scratch2/dima/k3_mmkopt/board/up/ root@10.0.3.2:/root/dima_k3_mmkopt/
