#!/bin/bash
source /scratch2/dima/k3_mmkopt/scripts/sshopts.sh
# fetch.sh NAME...: copy out/NAME.* and logs/NAME.out from the board into work/board/NAME/
for n in "$@"; do mkdir -p /scratch2/dima/k3_mmkopt/work/board/$n; rsync -a -e "ssh $SSHO" "root@10.0.3.2:/root/dima_k3_mmkopt/out/$n.*" "root@10.0.3.2:/root/dima_k3_mmkopt/logs/$n.out" /scratch2/dima/k3_mmkopt/work/board/$n/ 2>/dev/null; done
