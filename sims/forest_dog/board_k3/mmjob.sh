#!/bin/bash
# mmjob.sh TAG CMD... (inside an arbiter k3 job; submit with: arbiter submit k3 -f JOBFILE): stage the k3ir binary, the
# plans and $K3_DATA/mm (walker models, inputs, tables) to $K3_REMOTE (MANIFEST-gated), run CMD there (e.g. `./k3ir mm
# --models mm/prof_models.txt --tables ... --out mmout/prof`), then copy $K3_REMOTE/mmout back to $K3_DATA/mm/out/TAG.
set -e
: ${ARBITER_SSH:?run inside an arbiter job} ${K3_DATA:?} ${K3_REMOTE:?} ${K3IR_BIN:?}
TAG=$1; shift
bash $(cd "$(dirname "$0")" && pwd)/stage_mm.sh
$ARBITER_SSH "cd $K3_REMOTE && rm -rf mmout && mkdir -p mmout && $*"
mkdir -p $K3_DATA/mm/out/$TAG
$ARBITER_SSH "cd $K3_REMOTE && tar cf - mmout" | tar xf - -C $K3_DATA/mm/out/$TAG
echo "fetched to $K3_DATA/mm/out/$TAG"
