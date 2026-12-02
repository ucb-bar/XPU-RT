#!/bin/bash
# fetch_third_party.sh DIR: the pinned external code and models of runtime/speech (nothing of it is committed here).
#   whisper.cpp v1.9.6 = 96ec4d9 (MIT), libfvad 532ab66 (WebRTC VAD, BSD-3-Clause),
#   models: ggml Whisper tiny.en / base.en (f16, q8_0, q5_1; MIT, openai/whisper weights), Silero VAD v6.2.0 / v5.1.2
#   ggml ports (MIT, snakers4/silero-vad).
set -euo pipefail
D=${1:?dir}; mkdir -p $D/models; cd $D
[ -d whisper.cpp ] || git clone -q --branch v1.9.6 https://github.com/ggml-org/whisper.cpp
git -C whisper.cpp rev-parse --short HEAD | grep -q 96ec4d9
[ -d libfvad ] || { git clone -q https://github.com/dpirch/libfvad && git -C libfvad checkout -q 532ab66; }
for m in tiny.en base.en tiny.en-q8_0 base.en-q8_0 tiny.en-q5_1 base.en-q5_1; do
  [ -f models/ggml-$m.bin ] || curl -sfL -o models/ggml-$m.bin https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-$m.bin; done
for v in silero-v6.2.0 silero-v5.1.2; do
  [ -f models/ggml-$v.bin ] || curl -sfL -o models/ggml-$v.bin https://huggingface.co/ggml-org/whisper-vad/resolve/main/ggml-$v.bin; done
