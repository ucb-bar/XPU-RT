#!/bin/bash
# stage_mm.sh (inside an arbiter k3 job): copy the k3ir binary, the plans and $K3_DATA/mm (walker models, inputs, tables,
# serve spec) to $K3_REMOTE, MANIFEST-gated.
set -e
: ${ARBITER_SSH:?run inside an arbiter job} ${K3_DATA:?} ${K3_REMOTE:?} ${K3IR_BIN:?}
cd $K3_DATA
T=$(mktemp -d /tmp/k3mm.XXXX); : > $T/MANIFEST
ln -s $K3IR_BIN $T/k3ir; echo "k3ir $(sha256sum $K3IR_BIN | cut -c1-16)" >> $T/MANIFEST
for f in clipq/pk.plan clipq/pk.wblob clipq/pk.cblob da2_16/pk.plan da2_16/pk.wblob da2_16/pk.cblob \
         yolo16/pk.plan yolo16/pk.wblob yolo16/pk.cblob vipl/pk.plan vipl/pk.wblob vipl/pk.cblob vipl/in1.bin \
         loco/pk.plan loco/pk.wblob loco/pk.cblob loco/win_5.bin loco/sched_5.bin loco/temb.bin \
         $(cd $K3_DATA && find mm -maxdepth 4 -type f ! -path 'mm/out/*' | sort); do
  mkdir -p $T/$(dirname $f); ln -s $K3_DATA/$f $T/$f; echo "$f $(sha256sum $f | cut -c1-16)" >> $T/MANIFEST
done
if $ARBITER_SSH "cat $K3_REMOTE/MANIFEST.mm 2>/dev/null" | cmp -s - $T/MANIFEST; then echo "board files up to date"; else
  (cd $T && cp MANIFEST MANIFEST.mm && tar chf - .) | $ARBITER_SSH "mkdir -p $K3_REMOTE && cd $K3_REMOTE && tar xf - && chmod +x k3ir"; fi
rm -rf $T
