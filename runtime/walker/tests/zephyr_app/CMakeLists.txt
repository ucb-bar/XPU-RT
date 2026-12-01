# Zephyr test app of the XPU-RT canonical walker: the walker core on the Zephyr OS layer, tables compiled in as C
# arrays (tools/xw_table.py to-c), the synth executor and the codegen executor (toy "generated" model whose kernels
# split through modelblaster_pool_parallelize_1d on walker teams).
#   west build -b qemu_riscv64/qemu_virt_riscv64/smp runtime/walker/tests/zephyr_app
cmake_minimum_required(VERSION 3.20.0)
find_package(Zephyr REQUIRED HINTS $ENV{ZEPHYR_BASE})
project(xw_zephyr_app)

set(XW ${CMAKE_CURRENT_SOURCE_DIR}/../..)
find_package(Python3 REQUIRED COMPONENTS Interpreter)
set(GEN ${CMAKE_CURRENT_BINARY_DIR}/xw_gen)
file(MAKE_DIRECTORY ${GEN})
# tables: tables/gen_tables.py writes the MMTABLE text files, xw_table.py to-c compiles each to a C array
execute_process(COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tables/gen_tables.py ${GEN}
                RESULT_VARIABLE rc)
if(rc)
  message(FATAL_ERROR "gen_tables.py failed")
endif()
set(TABLES t_synth_cyclic t_synth_lanes t_oneshot t_codegen)
foreach(t ${TABLES})
  execute_process(COMMAND ${Python3_EXECUTABLE} ${XW}/tools/xw_table.py to-c ${GEN}/${t}.txt --name ${t}
                          --out ${GEN}/${t}.c RESULT_VARIABLE rc)
  if(rc)
    message(FATAL_ERROR "xw_table.py to-c ${t} failed")
  endif()
  target_sources(app PRIVATE ${GEN}/${t}.c)
endforeach()

target_include_directories(app PRIVATE ${XW}/include ${XW}/exec/synth ${XW}/exec/codegen)
target_sources(app PRIVATE
  src/main.c
  ${XW}/src/xw_core.c
  ${XW}/src/xw_os_zephyr.c
  ${XW}/exec/synth/xw_exec_synth.c
  ${XW}/exec/codegen/xw_exec_codegen.c
  ${XW}/exec/codegen/xw_mbpool_shim.c)
