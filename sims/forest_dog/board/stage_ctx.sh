#!/bin/bash
# stage_ctx.sh (inside an arbiter job): copy the selected contexts ($VQ_CTX, model:variant) to the board as
# $VQ_REMOTE/ctx/<model>.bin, with a MANIFEST of sha256 prefixes; skips the copy when the board's MANIFEST matches.
set -e
: ${ARBITER_SSH:?run inside an arbiter job} ${VQ_DATA:?} ${VQ_REMOTE:?}
M=$VQ_DATA/models; B=$VQ_REMOTE/ctx
SEL=${VQ_CTX:-clip:w8a16 da2:fp16 vipl:w8a8h1.25mix yolo:w8a8}
T=$(mktemp -d /tmp/vqstage.XXXX); : > $T/MANIFEST
for mv in $SEL; do m=${mv%%:*}; v=${mv##*:}; ln -s $M/$m/ctx/${m}_$v.bin $T/$m.bin; echo "$m ${m}_$v.bin $(sha256sum $M/$m/ctx/${m}_$v.bin | cut -c1-16)" >> $T/MANIFEST; done
cat $T/MANIFEST
if $ARBITER_SSH "cat $B/MANIFEST 2>/dev/null" | cmp -s - $T/MANIFEST; then echo "board ctx up to date"; else
  (cd $T && tar chf - *.bin MANIFEST) | $ARBITER_SSH "mkdir -p $B && cd $B && tar xf - && ls -la"; fi
rm -rf $T
