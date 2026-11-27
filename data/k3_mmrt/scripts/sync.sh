#!/bin/bash
source /scratch2/dima/k3_mmrt/scripts/sshopts.sh
# sync.sh: push board/up to /root/dima_k3_mmrt (no lock needed: file copy only)
rsync -a -e "ssh $SSHO" /scratch2/dima/k3_mmrt/board/up/ root@10.0.3.2:/root/dima_k3_mmrt/
