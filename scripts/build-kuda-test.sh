#!/usr/bin/env bash
# build a standalone KUDA-Vulkan test program: SRC=port/test/xxx.c BIN=name bash scripts/build-kuda-test.sh
set -euo pipefail
R=~/q8b-kuda/src/ewokos; P=~/q8b-kuda/port; KUDA=$R/projects/kuda; OUT=~/q8b-kuda/build-llm-vk
# KUDA core compiled from a copy with KUDA_MAX_KERNELS raised 64 -> 128 (the image has 68 kernels since the IQ expert kernels); upstream stays untouched
KS=$OUT/kuda-src-$(basename "${BIN:-q4e}"); rm -rf $KS; cp -r $KUDA/libs/kuda/src $KS; sed -i 's/^#define KUDA_MAX_KERNELS 64$/#define KUDA_MAX_KERNELS 128/' $KS/internal.h; grep -q 'KUDA_MAX_KERNELS 128' $KS/internal.h
CORE=$(ls $KS/*.c | grep -vE '/(backend_ga10b|backend_orin|ga10b)\.c$')
cc -std=gnu99 -O2 -w -I"$KUDA/include" -I"$KS" -I$P -I$HOME/q8b-kuda/src/llama.cpp/ggml/src -I$HOME/q8b-kuda/src/llama.cpp/ggml/include -I"$KUDA/libs/kuda/ops" ${SRC:?} $CORE $P/backend_vk.c ${EXTRA_LIBS:-} -lm -lpthread -lvulkan -o $OUT/${BIN:?}
echo "built $OUT/$BIN"
