#!/usr/bin/env bash
# Builds the qwen4exp engine: moe/engine/q4e.c -> build-llm-vk/q4e
# Since 2026-12-09 the default build includes the Hexagon NPU path (step N2: dense prefill matmuls on the NPU, on at run time unless Q4E_NPU=0); it needs
# scripts/build-npu.sh first (DSP library build-npu/dsp/libq8bnpu_skel.so + qaic stub).  Without those it builds the GPU-only engine.  NPU=0 forces GPU-only.
# build-llm-vk/q4e-npu is kept as a link to q4e for the step-N2 scripts.
set -euo pipefail
R=~/q8b-kuda/src/ewokos; P=~/q8b-kuda/port; KUDA=$R/projects/kuda; OUT=~/q8b-kuda/build-llm-vk
# KUDA core compiled from a copy with KUDA_MAX_KERNELS raised 64 -> 128 (the image has 68 kernels since the IQ expert kernels); upstream stays untouched
KS=$OUT/kuda-src-$(basename "${BIN:-q4e}"); rm -rf $KS; cp -r $KUDA/libs/kuda/src $KS; sed -i 's/^#define KUDA_MAX_KERNELS 64$/#define KUDA_MAX_KERNELS 128/' $KS/internal.h; grep -q 'KUDA_MAX_KERNELS 128' $KS/internal.h
CORE=$(ls $KS/*.c | grep -vE '/(backend_ga10b|backend_orin|ga10b)\.c$')
H=~/q8b-kuda/src/hexagon-sdk/6.7.0.0; BN=~/q8b-kuda/build-npu/dsp
NPU=${NPU:-auto}
if [ "$NPU" = auto ]; then
  if [ -f $BN/q8bnpu_stub.c ] && [ -f $BN/libq8bnpu_skel.so ] && [ -d $H/incs ]; then NPU=1; else NPU=0; echo "NPU library or SDK headers missing: building the GPU-only engine (run scripts/build-npu.sh first)"; fi
fi
if [ "$NPU" = 1 ]; then
  cc -std=gnu99 -O2 -w -DQ4E_WITH_NPU -I"$KUDA/include" -I"$KS" -I$P -I$HOME/q8b-kuda/src/llama.cpp/ggml/src -I$HOME/q8b-kuda/src/llama.cpp/ggml/include -I"$KUDA/libs/kuda/ops" -I$HOME/q8b-kuda/moe/npu -I$BN -I$H/incs -I$H/incs/stddef \
    ~/q8b-kuda/moe/engine/q4e.c ~/q8b-kuda/moe/npu/npu.c $BN/q8bnpu_stub.c $CORE $P/backend_vk.c -lm -lpthread -lvulkan -lcdsprpc -o $OUT/q4e
  ln -sfn q4e $OUT/q4e-npu
  echo "built $OUT/q4e (with the NPU path; Q4E_NPU=0 at run time = GPU only)"
else
  cc -std=gnu99 -O2 -w -I"$KUDA/include" -I"$KS" -I$P -I$HOME/q8b-kuda/src/llama.cpp/ggml/src -I$HOME/q8b-kuda/src/llama.cpp/ggml/include -I"$KUDA/libs/kuda/ops" ~/q8b-kuda/moe/engine/q4e.c $CORE $P/backend_vk.c -lm -lpthread -lvulkan -o $OUT/q4e
  echo "built $OUT/q4e (GPU only)"
fi
