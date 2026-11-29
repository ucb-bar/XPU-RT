#!/bin/bash
source /scratch2/dima/k3_mmrt/scripts/sshopts.sh
# fetch.sh NAME...: copy out/NAME.* and logs/NAME.out from the board into work/board/NAME/
for n in "$@"; do mkdir -p /scratch2/dima/k3_mmrt/work/board/$n; rsync -a -e "ssh $SSHO" "root@10.0.3.2:/root/dima_k3_mmrt/out/$n.*" "root@10.0.3.2:/root/dima_k3_mmrt/logs/$n.out" /scratch2/dima/k3_mmrt/work/board/$n/ 2>/dev/null; done
