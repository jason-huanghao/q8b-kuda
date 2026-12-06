#!/usr/bin/env bash
# Phase 4.1: build llm + libkuda (CPU sim backend, NVIDIA cubin descriptors) on Linux and run --selftest.
# Mirrors projects/llm/scripts/run_sim_selftest.sh but writes outside the reference tree.
set -euo pipefail
R=~/q8b-kuda/src/ewokos
LLM=$R/projects/llm; KUDA=$R/projects/kuda; SYS=$R/system
OUT=~/q8b-kuda/build-llm-sim; mkdir -p $OUT
cd $LLM
cc -x c -std=gnu99 -Wall -O2 -DKUDA_SIM -DLLM_HOST \
   -Itests/host/shim -Iinclude -I"$KUDA/include" -I"$KUDA/libs/kuda/src" -I"$KUDA/libs/kuda/ops" \
   -I"$SYS/basic/libs/tinyjson/include" -I"$SYS/basic/libc/libewoksys/ewoksys/include" \
   bin/llm/llm.c bin/llm_server/llm_server.c libs/engine/src/llm.c libs/tok/src/tok.c \
   libs/gguf/src/gguf.c libs/gguf/src/dequant.c \
   "$KUDA"/libs/kuda/src/*.c "$KUDA"/libs/kuda/ops/*.cu \
   "$KUDA"/libs/kuda/ops/sim_kernels.c "$KUDA"/libs/kuda/ops/sim_perf.c \
   "$SYS/basic/libs/tinyjson/src/tinyjson.c" "$SYS/basic/libc/libewoksys/ewoksys/src/mstr.c" \
   tests/host/vfs_shim.c -lm -lpthread -o $OUT/llm_sim 2> $OUT/build.warnings
echo "built $OUT/llm_sim ($(wc -l < $OUT/build.warnings) warning lines)"
