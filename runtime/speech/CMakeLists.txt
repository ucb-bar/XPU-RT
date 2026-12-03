# runtime/speech: speech front end for language events (VAD + small ASR) on the VENTUNO CPU.
# Third-party code stays external and pinned (scripts/fetch_third_party.sh):
#   whisper.cpp v1.9.6 (96ec4d9, MIT) -> WHISPER_DIR      libfvad 532ab66 (WebRTC VAD, BSD-3-Clause) -> FVAD_DIR
#   cmake -S . -B build -DWHISPER_DIR=... -DFVAD_DIR=... -DCMAKE_BUILD_TYPE=Release && cmake --build build -j4
cmake_minimum_required(VERSION 3.16)
project(xpurt_speech C CXX)
set(CMAKE_CXX_STANDARD 17)
set(WHISPER_DIR "" CACHE PATH "whisper.cpp source tree")
set(FVAD_DIR "" CACHE PATH "libfvad source tree")
set(WHISPER_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(WHISPER_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(WHISPER_BUILD_SERVER OFF CACHE BOOL "" FORCE)
set(BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
add_subdirectory(${WHISPER_DIR} whisper)
file(GLOB FVAD_SRC ${FVAD_DIR}/src/*.c ${FVAD_DIR}/src/signal_processing/*.c ${FVAD_DIR}/src/vad/*.c)
add_library(fvad STATIC ${FVAD_SRC})
target_include_directories(fvad PUBLIC ${FVAD_DIR}/include)
add_executable(speech_bench tools/speech_bench.cpp)
target_link_libraries(speech_bench PRIVATE whisper fvad)
# vq-integ: C API for the XPU-RT walker (vad / asr model forms); the walker links libxs_speech.a + whisper + ggml
add_library(xs_speech STATIC src/xs_speech.cpp)
target_include_directories(xs_speech PUBLIC src)
target_link_libraries(xs_speech PUBLIC whisper)
