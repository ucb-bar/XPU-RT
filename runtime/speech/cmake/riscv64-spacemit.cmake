# k1-envelope: cross toolchain file for the SpacemiT K1 (riscv64 glibc, SpacemiT toolchain v1.1.2, GCC 14.3).
#   cmake -S runtime/speech -B BUILD -DCMAKE_TOOLCHAIN_FILE=runtime/speech/cmake/riscv64-spacemit.cmake \
#         -DSPACEMIT_TC=<toolchain bin dir> -DWHISPER_DIR=... -DFVAD_DIR=... -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=OFF
set(CMAKE_SYSTEM_NAME Linux)
set(CMAKE_SYSTEM_PROCESSOR riscv64)
if(NOT SPACEMIT_TC)
  set(SPACEMIT_TC "/scratch2/dima/misc_sw/merlin/riscv-tools-spacemit/spacemit-toolchain-linux-glibc-x86_64-v1.1.2/bin")
endif()
set(CMAKE_C_COMPILER ${SPACEMIT_TC}/riscv64-unknown-linux-gnu-gcc)
set(CMAKE_CXX_COMPILER ${SPACEMIT_TC}/riscv64-unknown-linux-gnu-g++)
set(CMAKE_FIND_ROOT_PATH_MODE_PROGRAM NEVER)
set(CMAKE_FIND_ROOT_PATH_MODE_LIBRARY ONLY)
set(CMAKE_FIND_ROOT_PATH_MODE_INCLUDE ONLY)
set(CMAKE_EXE_LINKER_FLAGS_INIT "-static")
