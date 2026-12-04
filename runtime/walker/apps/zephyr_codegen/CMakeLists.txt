# SPDX-License-Identifier: Apache-2.0
# Canonical XPU-RT walker on Zephyr with the codegen executor: the FireSim / Chipyard app (runtime/walker MIGRATION.md
# step 5). Replaces ModelBlaster's harness_xpurt + generated walker (pipeline/generate_xpurt_main.py) and
# modelblaster_pool.c with: xw_core.c, xw_os_zephyr.c, xw_exec_codegen.c, xw_mbpool_shim.c, the cell's tables
# (tools/xw_zephyr_ingest.py -> xw_table.py to-c) and its model glue. The models are ModelBlaster's generated code,
# compiled exactly as harness_xpurt compiles them: one OBJECT lib per (model, backend) with backend_rename's -D renames,
# MODELBLASTER_USE_POOL=1 (the pool calls land in the shim), per-backend weights, one buffers TU and test_io per model.
#
#   -DMB_ROOT=<ModelBlaster checkout>                 generated models, backend_rename, modelblaster_pool.h
#   -DMODEL_BACKENDS=gemmini_q31,rvv                  backends (impl index order of the tables)
#   -DMODEL_NAMES=a;b  -DMODEL_DIRS_BASE=<a base>;<b base>   per model: <base>/<backend>/{model,kernels,weights}.c
#   -DXWFS_GEN=<dir>     xw_main.txt [xw_warm.txt] xwfs_glue.c xwfs_cfg.h (tools/xw_zephyr_ingest.py)
#   -DXWFS_SCHED_C=<sched>.c                          ModelBlaster's dispatch table (trace metadata); <sched>.h beside it
#   -DMODELBLASTER_KERNEL_CFLAGS_<BS>=...             per-backend kernel cflags (as harness_xpurt)
cmake_minimum_required(VERSION 3.20.0)
foreach(v MB_ROOT MODEL_BACKENDS MODEL_NAMES MODEL_DIRS_BASE XWFS_GEN XWFS_SCHED_C)
  if(NOT DEFINED ${v})
    message(FATAL_ERROR "zephyr_codegen requires -D${v}")
  endif()
endforeach()
string(REPLACE "," ";" MODEL_BACKENDS "${MODEL_BACKENDS}")
find_package(Zephyr REQUIRED HINTS $ENV{ZEPHYR_BASE})
project(xw_zephyr_codegen)

set(XW ${CMAKE_CURRENT_SOURCE_DIR}/../..)
find_package(Python3 REQUIRED COMPONENTS Interpreter)
set(GEN ${CMAKE_CURRENT_BINARY_DIR}/xw_gen)
file(MAKE_DIRECTORY ${GEN})
set(_tabs xw_main)
if(EXISTS ${XWFS_GEN}/xw_warm.txt)
  list(APPEND _tabs xw_warm)
endif()
foreach(t ${_tabs})
  string(REPLACE "xw_" "xwfs_" _nm ${t})
  execute_process(COMMAND ${Python3_EXECUTABLE} ${XW}/tools/xw_table.py to-c ${XWFS_GEN}/${t}.txt --name ${_nm}
                          --out ${GEN}/${t}.c RESULT_VARIABLE rc)
  if(rc)
    message(FATAL_ERROR "xw_table.py to-c ${t} failed")
  endif()
  target_sources(app PRIVATE ${GEN}/${t}.c)
endforeach()

# per-model headers staged as <name>_model.h / <name>_test_io.h (harness_xpurt's convention)
set(_STAGE ${CMAKE_CURRENT_BINARY_DIR}/models)
file(MAKE_DIRECTORY ${_STAGE})
list(GET MODEL_BACKENDS 0 _PB)
list(LENGTH MODEL_NAMES _n)
math(EXPR _last "${_n} - 1")
set(_POOL_INC ${MB_ROOT}/runtime/modelblaster_pool ${MB_ROOT}/runtime)
foreach(_i RANGE ${_last})
  list(GET MODEL_NAMES ${_i} _name)
  list(GET MODEL_DIRS_BASE ${_i} _base)
  configure_file(${_base}/${_PB}/model.h ${_STAGE}/${_name}_model.h COPYONLY)
  file(READ ${_base}/${_PB}/test_io.h _tio)
  string(REPLACE "#include \"model.h\"" "#include \"${_name}_model.h\"" _tio "${_tio}")
  file(WRITE ${_STAGE}/${_name}_test_io.h "${_tio}")
  foreach(_bs IN LISTS MODEL_BACKENDS)
    set(_bd ${_base}/${_bs})
    execute_process(COMMAND ${CMAKE_COMMAND} -E env "PYTHONPATH=${MB_ROOT}/.."
                      ${Python3_EXECUTABLE} -m modelblaster.pipeline.backend_rename --ir ${_base}/graph.json
                      --backend ${_bs} --separator ";"
                    OUTPUT_VARIABLE _rf OUTPUT_STRIP_TRAILING_WHITESPACE RESULT_VARIABLE rc)
    if(rc)
      message(FATAL_ERROR "backend_rename failed for ${_name}/${_bs}")
    endif()
    set(_defs "")
    foreach(_f IN LISTS _rf)
      string(REGEX REPLACE "^-D" "" _kv "${_f}")
      list(APPEND _defs "${_kv}")
    endforeach()
    set(_o xw_${_name}_${_bs}_objs)
    add_library(${_o} OBJECT ${_bd}/model.c ${_bd}/kernels.c)
    target_include_directories(${_o} PRIVATE ${_bd} ${_POOL_INC})
    target_link_libraries(${_o} PRIVATE zephyr_interface)
    target_compile_definitions(${_o} PRIVATE MODELBLASTER_USE_POOL=1 MODELBLASTER_DISABLE_UNMANGLED=1 ${_defs})
    string(TOUPPER "MODELBLASTER_KERNEL_CFLAGS_${_bs}" _cv)
    if(DEFINED ${_cv} AND NOT "${${_cv}}" STREQUAL "")
      set_source_files_properties(${_bd}/kernels.c TARGET_DIRECTORY ${_o} PROPERTIES COMPILE_OPTIONS "${${_cv}}")
    endif()
    add_library(xw_${_name}_${_bs}_w OBJECT ${_bd}/weights.c)
    target_include_directories(xw_${_name}_${_bs}_w PRIVATE ${_bd})
    target_link_libraries(xw_${_name}_${_bs}_w PRIVATE zephyr_interface)
    target_compile_definitions(xw_${_name}_${_bs}_w PRIVATE MODELBLASTER_DISABLE_UNMANGLED=1)
    target_link_libraries(app PRIVATE ${_o} xw_${_name}_${_bs}_w)
  endforeach()
  add_library(xw_${_name}_buf OBJECT ${_base}/${_PB}/buffers.c)
  target_include_directories(xw_${_name}_buf PRIVATE ${_base}/${_PB})
  target_link_libraries(xw_${_name}_buf PRIVATE zephyr_interface)
  target_link_libraries(app PRIVATE xw_${_name}_buf)
  if(EXISTS ${_base}/${_PB}/test_io.S)
    add_library(xw_${_name}_tio OBJECT ${_base}/${_PB}/test_io.S)
    set_source_files_properties(${_base}/${_PB}/test_io.S PROPERTIES LANGUAGE ASM)
    target_include_directories(xw_${_name}_tio PRIVATE ${_base}/${_PB})
    target_link_libraries(xw_${_name}_tio PRIVATE zephyr_interface)
    target_link_libraries(app PRIVATE xw_${_name}_tio)
  endif()
endforeach()

get_filename_component(_sched_dir ${XWFS_SCHED_C} DIRECTORY)
target_include_directories(app PRIVATE ${XW}/include ${XW}/exec/codegen ${CMAKE_CURRENT_SOURCE_DIR}/src ${XWFS_GEN}
                           ${_STAGE} ${_sched_dir} ${_POOL_INC})
target_compile_definitions(app PRIVATE MODELBLASTER_DISABLE_UNMANGLED=1)
target_sources(app PRIVATE
  src/main.c
  ${XWFS_GEN}/xwfs_glue.c
  ${XWFS_SCHED_C}
  ${XW}/src/xw_core.c
  ${XW}/src/xw_os_zephyr.c
  ${XW}/exec/codegen/xw_exec_codegen.c
  ${XW}/exec/codegen/xw_mbpool_shim.c)
# the generated models' gp-relative relax fix (harness_xpurt)
zephyr_link_libraries(-Wl,--no-relax)
message(STATUS "xw zephyr_codegen: backends=${MODEL_BACKENDS} models=${MODEL_NAMES} tables=${_tabs}")
