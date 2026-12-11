#!/bin/bash
# ARBITER JOB (k1, k1-envelope): speech front end (runtime/speech, whisper.cpp v1.9.6 + libfvad) on the SpacemiT K1
# (8x X60 @ 1.6 GHz; IME on harts 0-3). The binary is cross-built on the host (static, no cmake on the board):
#   cmake -S runtime/speech -B BUILD -DCMAKE_TOOLCHAIN_FILE=runtime/speech/cmake/riscv64-spacemit.cmake \
#     -DWHISPER_DIR=... -DFVAD_DIR=... -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=OFF -DGGML_OPENMP=ON \
#     -DGGML_RV_ZICBOP=OFF -DOpenMP_gomp_LIBRARY=<toolchain>/riscv64-unknown-linux-gnu/lib/libgomp.a
#   (ggml RVV path: -march=rv64gcv_zfh_zvfh_zihintpause). Opt-in variant: add -DGGML_CPU_RISCV64_SPACEMIT=ON
#   -DGGML_RV_ZBA=ON (upstream ggml SpacemiT IME backend, IME1 on harts 0-3; same model file, different kernels).
# STAGE: dir with bin/speech_bench, models/ggml-{tiny.en-q8_0,silero-v6.2.0}.bin, clips/*.wav and clips/list_board*.tsv
# (paths rewritten to $D/clips). Usage (inside an arbiter job; board reached only through $ARBITER_SSH):
#   k1_job_arbiter.sh STAGE OUT upload_vad | asr CPUS THREADS AC [BIN] | cleanup
set -uo pipefail
S="$ARBITER_SSH"; ST=$1; OUT=$2; MODE=$3; shift 3; D=${K1_SPEECH_DIR:-/root/dima_k1_envelope/speech}
pre() { $S "echo START \$(date -Is) load=\$(cut -d' ' -f1-3 /proc/loadavg); df -h /root | tail -1"; }
case $MODE in
upload_vad)
  tar -C $ST -cf - bin models clips | $S "mkdir -p $D && tar -C $D -xf - && du -sh $D" || exit 3
  pre; $S "cd $D && taskset -c 0 ./bin/speech_bench vad clips/list_board.tsv models/ggml-silero-v6.2.0.bin --threads 1" | tee $OUT/vad_h0.log ;;
asr)
  CPUS=$1; T=$2; AC=$3; BIN=${4:-speech_bench}; pre
  $S "cd $D && taskset -c $CPUS ./bin/$BIN asr clips/list_board_sub.tsv models/ggml-tiny.en-q8_0.bin --threads $T --audio-ctx $AC --reps 1" 2>&1 | tee $OUT/asr_${BIN}_c${CPUS}_t${T}_ac${AC}.log ;;
cleanup)
  $S "rm -rf $D; df -h /root | tail -1" ;;
esac
