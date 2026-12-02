#!/bin/bash
# kit.sh: build the board kit in $VQ_WALKER/stage: the canonical walker sources (this checkout's runtime/walker and the
# ModelBlaster interp tree $WALKER_MB), one held-out input frame per network (board/export.py, eval frame 0), the walker
# models file (whole QNN contexts as `qrun` units on the HTP, staged by board/stage_ctx.sh to $VQ_REMOTE/ctx), the
# walker groups and one isolated profiling table per network.
set -e
H=$(cd "$(dirname "$0")" && pwd); XPU=$(cd $H/../../.. && pwd)
: ${VQ_DATA:?} ${VQ_WALKER:?} ${VQ_WALKER_REMOTE:?} ${VQ_REMOTE:?} ${VQ_TOOLS:?} ${WALKER_MB:?}
S=$VQ_WALKER/stage; D=$VQ_WALKER_REMOTE
rm -rf $S; mkdir -p $S/src/XPU-RT/runtime $S/in $S/tabs
cp -r $WALKER_MB $S/src/mb
cp -r $XPU/runtime/walker $S/src/XPU-RT/runtime/walker && rm -rf $S/src/XPU-RT/runtime/walker/build
for m in clip da2 vipl yolo; do
  mkdir -p $S/in/$m; cp $VQ_DATA/models/$m/in/eval00/*.raw $S/in/$m/
  head -1 $VQ_DATA/models/$m/eval_list.txt | sed "s#$VQ_DATA/models/$m/in/eval00#$D/in/$m#g" > $S/in/$m/lat_list.txt
done
{ echo "# forest_dog board networks: whole QNN contexts (board/stage_ctx.sh) on the HTP, inputs: held-out frame 0"
  for m in clip da2 vipl yolo; do echo "model $m@H qrun htp 100 $VQ_REMOTE/ctx/$m.bin $D/in/$m/lat_list.txt"; done; } > $S/tabs/fd.models
python3 $VQ_TOOLS/vq_tools.py groups $S/tabs/fd.models --out $VQ_WALKER/groups.json
python3 $VQ_TOOLS/vq_tools.py proftables $VQ_WALKER/groups.json --nodes clipseg=clip,da2=da2,viplanner=vipl,yolo=yolo \
  --widths H=1 --epochs 12 --warm 2 --outdir $S/tabs/prof
chmod -R a+rX $VQ_WALKER          # arbiter jobs run as another user
echo "kit: $S ($(du -sh $S | cut -f1))"
