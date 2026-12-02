#!/bin/bash
# stage.sh (inside an arbiter k3 job): copy the k3ir binary and every file the model table names to $K3_REMOTE, with a
# MANIFEST of sha256 prefixes; skips the copy when the board's MANIFEST matches.
set -e
: ${ARBITER_SSH:?run inside an arbiter job} ${K3_DATA:?} ${K3_REMOTE:?} ${K3IR_BIN:?}
MT=${K3_MODELS:-models.txt}
cd $K3_DATA
FILES="$MT $(awk '$1=="model"{print $5".plan", $5".wblob", $5".cblob"; for(i=1;i<NF;i++) if($i=="cond") print $(i+1)}' $MT)"
T=$(mktemp -d /tmp/k3stage.XXXX); : > $T/MANIFEST
ln -s $K3IR_BIN $T/k3ir; echo "k3ir $(sha256sum $K3IR_BIN | cut -c1-16)" >> $T/MANIFEST
for f in $FILES; do mkdir -p $T/$(dirname $f); ln -s $K3_DATA/$f $T/$f; echo "$f $(sha256sum $f | cut -c1-16)" >> $T/MANIFEST; done
cat $T/MANIFEST
if $ARBITER_SSH "cat $K3_REMOTE/MANIFEST 2>/dev/null" | cmp -s - $T/MANIFEST; then echo "board files up to date"; else
  (cd $T && tar chf - .) | $ARBITER_SSH "mkdir -p $K3_REMOTE && cd $K3_REMOTE && tar xf - && chmod +x k3ir && ls -la"; fi
rm -rf $T
