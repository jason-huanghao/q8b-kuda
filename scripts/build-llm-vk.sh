#!/usr/bin/env bash
# Phase 4.3: llm + libkuda core + backend_vk.c (Vulkan) on Linux. No CPU-sim twins linked (weak empty registry).
# -DLLM_HOST is required by llm_server.c on Linux; it also enables Gemma-only host dereferences of device pointers (k_scale, g4_ple_prepare) - invalid for BDA, so Gemma is out of scope.
set -euo pipefail
R=~/q8b-kuda/src/ewokos; P=~/q8b-kuda/port
LLM=$R/projects/llm; KUDA=$R/projects/kuda; SYS=$R/system
OUT=~/q8b-kuda/build-llm-vk; mkdir -p $OUT
ENGINE=${ENGINE_SRC:-$HOME/q8b-kuda/build-llm-sim/patched/llm_engine.c}
CORE=$(ls $KUDA/libs/kuda/src/*.c | grep -vE '/(backend_ga10b|backend_orin|ga10b)\.c$')
cd $LLM
cc -x c -std=gnu99 ${OPT:--O2} -w ${EXTRA:-} \
   -Itests/host/shim -Iinclude -I"$KUDA/include" -I"$KUDA/libs/kuda/src" -I$P -I"$KUDA/libs/kuda/ops" -DLLM_HOST \
   -I"$SYS/basic/libs/tinyjson/include" -I"$SYS/basic/libc/libewoksys/ewoksys/include" \
   ${MAIN_SRC:-$HOME/q8b-kuda/build-llm-sim/patched/llm_main.c} bin/llm_server/llm_server.c $ENGINE libs/tok/src/tok.c \
   libs/gguf/src/gguf.c libs/gguf/src/dequant.c libs/gguf/src/quant.c \
   $CORE $P/backend_vk.c \
   "$SYS/basic/libs/tinyjson/src/tinyjson.c" "$SYS/basic/libc/libewoksys/ewoksys/src/mstr.c" \
   tests/host/vfs_shim.c -lm -lpthread -lvulkan -o $OUT/${BIN:-llm_vk}
echo "built $OUT/${BIN:-llm_vk}"
