#!/usr/bin/env bash
# Builds the NPU library (moe/npu): the DSP skel libq8bnpu_skel.so with the Hexagon SDK 6.7 (x86 tools run under
# qemu-user binfmt with a private x86 sysroot) and the host probe build-llm-vk/npu_probe (KUDA Vulkan backend + FastRPC).
# Run the probe with: ADSP_LIBRARY_PATH=~/q8b-kuda/build-npu/dsp build-llm-vk/npu_probe [MB ...]
set -euo pipefail
Q=~/q8b-kuda
export QEMU_LD_PREFIX=$Q/src/x86-sysroot
export HEXAGON_SDK_ROOT=$Q/src/hexagon-sdk/6.7.0.0
export HEXAGON_TOOLS_ROOT=$HEXAGON_SDK_ROOT/tools/HEXAGON_Tools/21.0.04
FORK_HTP=$Q/src/llama.cpp-npu/ggml/src/ggml-hexagon/htp
B=$Q/build-npu
cmake -S $Q/moe/npu/dsp -B $B/dsp -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_TOOLCHAIN_FILE=$Q/moe/npu/dsp/cmake-toolchain.cmake -DDSP_VERSION=v68 -DPREBUILT_LIB_DIR=toolv21_v68 \
  -DHEXAGON_SDK_ROOT=$HEXAGON_SDK_ROOT -DHEXAGON_TOOLS_ROOT=$HEXAGON_TOOLS_ROOT -DFORK_HTP=$FORK_HTP >/dev/null
ninja -C $B/dsp
# host side: qaic's stub + npu.c + the probe, linked with the KUDA core and the Vulkan backend
R=$Q/src/ewokos; P=$Q/port; KUDA=$R/projects/kuda; OUT=$Q/build-llm-vk
CORE=$(ls $KUDA/libs/kuda/src/*.c | grep -vE '/(backend_ga10b|backend_orin|ga10b)\.c$')
NPU_INC="-I$Q/moe/npu -I$B/dsp -I$HEXAGON_SDK_ROOT/incs -I$HEXAGON_SDK_ROOT/incs/stddef"
cc -std=gnu99 -O2 -w -I"$KUDA/include" -I"$KUDA/libs/kuda/src" -I$P -I"$KUDA/libs/kuda/ops" $NPU_INC \
  $Q/moe/npu/npu_probe.c $Q/moe/npu/npu.c $B/dsp/q8bnpu_stub.c $CORE $P/backend_vk.c \
  -lm -lpthread -lvulkan -lcdsprpc -o $OUT/npu_probe
echo "built $B/dsp/libq8bnpu_skel.so and $OUT/npu_probe"
