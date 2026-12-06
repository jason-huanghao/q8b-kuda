#!/usr/bin/env bash
# Phase 4.1: llm + libkuda core + Q8B BSP (image parser + sim twins, g2d stubbed) on Linux, CPU sim backend.
# The core file list follows projects/kuda/libs/kuda/Makefile (ORIN_PENDING excluded). Reference tree is only read.
set -euo pipefail
R=~/q8b-kuda/src/ewokos; P=~/q8b-kuda/port
LLM=$R/projects/llm; KUDA=$R/projects/kuda; SYS=$R/system
BSP=$R/hardwares/qcom/8gen3/system/libs
OUT=~/q8b-kuda/build-llm-sim; mkdir -p $OUT
CORE=$(ls $KUDA/libs/kuda/src/*.c | grep -vE '/(backend_ga10b|backend_orin|ga10b)\.c$')
cd $LLM
cc -x c -std=gnu99 ${OPT:--O2} -w -DKUDA_SIM -DLLM_HOST \
   -Itests/host/shim -Iinclude -I"$KUDA/include" -I"$KUDA/libs/kuda/src" -I"$KUDA/libs/kuda/ops" \
   -I$BSP/kuda/include -I$BSP/adreno/include -I$SYS/gui/libs/g2dclient/include \
   -I"$SYS/basic/libs/tinyjson/include" -I"$SYS/basic/libc/libewoksys/ewoksys/include" \
   bin/llm/llm.c bin/llm_server/llm_server.c ${ENGINE_SRC:-libs/engine/src/llm.c} libs/tok/src/tok.c \
   libs/gguf/src/gguf.c libs/gguf/src/dequant.c libs/gguf/src/quant.c \
   $CORE $BSP/kuda/src/backend.c $BSP/kuda/src/image.c $P/g2d_stubs.c \
   "$KUDA"/libs/kuda/ops/*.cu "$KUDA"/libs/kuda/ops/sim_kernels.c "$KUDA"/libs/kuda/ops/sim_perf.c \
   "$SYS/basic/libs/tinyjson/src/tinyjson.c" "$SYS/basic/libc/libewoksys/ewoksys/src/mstr.c" \
   tests/host/vfs_shim.c -lm -lpthread -o $OUT/${BIN:-llm_sim}
echo "built $OUT/llm_sim"
