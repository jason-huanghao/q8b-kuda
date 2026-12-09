# q8b-kuda NPU library, DSP side (Hexagon V68).  Built by scripts/build-npu.sh (hexagon-clang and qaic run under qemu-user).
cmake_minimum_required(VERSION 3.22.2)
project(q8bnpu-dsp C CXX ASM)
include(${HEXAGON_SDK_ROOT}/build/cmake/hexagon_fun.cmake)
include_directories(${HEXAGON_SDK_ROOT}/incs ${HEXAGON_SDK_ROOT}/incs/stddef ${CMAKE_CURRENT_SOURCE_DIR} ${CMAKE_CURRENT_SOURCE_DIR}/.. ${CMAKE_CURRENT_BINARY_DIR} ${FORK_HTP})
add_library(q8bnpu_skel SHARED q8bnpu.c q8bnpu_mm.c ${CMAKE_CURRENT_BINARY_DIR}/q8bnpu_skel.c)
target_compile_definitions(q8bnpu_skel PRIVATE NDEBUG=1)
target_compile_options(q8bnpu_skel PRIVATE -O3 -Wno-error)
build_idl(${CMAKE_CURRENT_SOURCE_DIR}/../q8bnpu.idl q8bnpu_skel)
add_custom_command(TARGET q8bnpu_skel POST_BUILD
    COMMAND python3 ${FORK_HTP}/htp-swiv.py -i $<TARGET_FILE:q8bnpu_skel> -o $<TARGET_FILE:q8bnpu_skel> VERBATIM)
install(TARGETS q8bnpu_skel)
