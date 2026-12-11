#!/bin/bash
# ARBITER JOB (qcom, vq-newcomp): speech front end (runtime/speech, whisper.cpp v1.9.6 + libfvad) on the VENTUNO CPU.
# cores: 0-3 Cortex-A78C, 4-7 Cortex-A55.
# usage: speech.sh build | vad | asr MODEL [LIST [CFGS]]   (CFGS: "cores:threads:audio_ctx ...")
#  build: upload sources / models / clips, cmake build on the board (GGML native: armv8.2 dotprod fp16)
#  vad:   Silero (whisper.cpp ggml) + WebRTC (libfvad) per-frame cost, one A78C core and one A55 core
#  asr:   MODEL x {4 A78C full ctx (1500), 4 A78C ctx 750 (15 s), 2 A78C 750, 1 A78C 750, 4 A55 750} on the 24-clip subset
XR=${XPURT_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)}   # XPU-RT checkout (default: this one)
set -uo pipefail
S="$ARBITER_SSH"; W=${XPURT_STUDY_ROOT:-$HOME/xpurt_studies}/vq_newcomp; D=/home/arduino/xpurt_vq_newcomp/speech; MODE=$1; MODEL=${2:-}; LIST=${3:-list_board_sub.tsv}; CFGS=${4:-0-3:4:0 0-3:4:750 0-3:2:750 3:1:750 4-7:4:750}
if [ $MODE = build ]; then
  rm -rf $W/stage/speech && mkdir -p $W/stage/speech && cp -r $XR/runtime/speech/{CMakeLists.txt,tools,scripts} $W/stage/speech/
  tar -C $W -chf - --exclude=.git third_party/whisper.cpp third_party/libfvad stage/speech speech/models speech/clips | $S "mkdir -p $D && cd $D && rm -rf third_party stage && tar -xf -" || exit 1
  $S "bash -s" <<X
cd $D; export PATH=\$PATH:/usr/bin:/bin; echo START \$(date -Is)
cmake -S stage/speech -B build -DWHISPER_DIR=$D/third_party/whisper.cpp -DFVAD_DIR=$D/third_party/libfvad -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=ON > cmake.log 2>&1 || { tail cmake.log; exit 1; }
grep -iE "ARM feature|GGML_NATIVE|march|Adding CPU" cmake.log | head
taskset -c 0-3 cmake --build build -j4 > build.log 2>&1; rc=\$?; grep -E " error|Error " build.log | head; ls -la build/speech_bench; echo END \$(date -Is) rc=\$rc
X
  exit $?
fi
tar -C $W -cf - speech/clips/list_board.tsv speech/clips/list_board_sub.tsv | $S "tar -C $D -xf -" || exit 1
$S "bash -s" <<X
cd $D; B=$D/build/speech_bench; L=$D/speech/clips/$LIST; M=$D/speech/models; echo START \$(date -Is) load=\$(cut -d' ' -f1-3 /proc/loadavg)
case $MODE in
vad)
  for c in 3 7; do for v in silero-v6.2.0 silero-v5.1.2; do echo "== core \$c \$v"; taskset -c \$c \$B vad $D/speech/clips/list_board.tsv \$M/ggml-\$v.bin --threads 1 | grep RESULT; done; done ;;
asr)
  for cf in $CFGS; do cs=\${cf%%:*}; r=\${cf#*:}; t=\${r%%:*}; ac=\${r#*:}
    echo "== cores \$cs threads \$t audio_ctx \$ac"
    taskset -c \$cs \$B asr \$L \$M/ggml-$MODEL.bin --threads \$t --audio-ctx \$ac --reps 1
  done ;;
esac
echo END \$(date -Is)
X
