#!/bin/bash
# qd.sh 'CMD' : run CMD (QAIRT host tools) in the $QNN_IMAGE container, with $QAIRT_SDK at /qnn and $VQ_DATA and
# this directory mounted at their own paths, from the current directory (which must lie under one of them).
set -e
: ${QAIRT_SDK:?set QAIRT_SDK} ${VQ_DATA:?set VQ_DATA}
H=$(cd "$(dirname "$0")" && pwd)
exec ${DOCKER:-docker} run --rm -u $(id -u):$(id -g) -e HOME=/tmp -v $QAIRT_SDK:/qnn:ro -v $VQ_DATA:$VQ_DATA -v $H:$H:ro \
  -w "$PWD" ${QNN_IMAGE:-qnn-convert} bash -c "export QNN_SDK_ROOT=/qnn PATH=/qnn/bin/x86_64-linux-clang:\$PATH PYTHONPATH=/qnn/lib/python LD_LIBRARY_PATH=/qnn/lib/x86_64-linux-clang; $*"
