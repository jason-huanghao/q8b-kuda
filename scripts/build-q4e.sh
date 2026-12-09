#!/usr/bin/env bash
# Builds the qwen4exp engine: moe/engine/q4e.c -> build-llm-vk/q4e
set -euo pipefail
R=~/q8b-kuda/src/ewokos; P=~/q8b-kuda/port; KUDA=$R/projects/kuda; OUT=~/q8b-kuda/build-llm-vk
CORE=$(ls $KUDA/libs/kuda/src/*.c | grep -vE '/(backend_ga10b|backend_orin|ga10b)\.c$')
if [ "${NPU:-0}" = 1 ]; then   # step N2: dense prefill matmuls on the Hexagon NPU (Q4E_NPU=1 at run time); needs scripts/build-npu.sh first (DSP library + qaic stub)
  H=~/q8b-kuda/src/hexagon-sdk/6.7.0.0; BN=~/q8b-kuda/build-npu/dsp
  cc -std=gnu99 -O2 -w -DQ4E_WITH_NPU -I"$KUDA/include" -I"$KUDA/libs/kuda/src" -I$P -I"$KUDA/libs/kuda/ops" -I$HOME/q8b-kuda/moe/npu -I$BN -I$H/incs -I$H/incs/stddef \
    ~/q8b-kuda/moe/engine/q4e.c ~/q8b-kuda/moe/npu/npu.c $BN/q8bnpu_stub.c $CORE $P/backend_vk.c -lm -lpthread -lvulkan -lcdsprpc -o $OUT/q4e-npu
  echo "built $OUT/q4e-npu"; exit 0
fi
cc -std=gnu99 -O2 -w -I"$KUDA/include" -I"$KUDA/libs/kuda/src" -I$P -I"$KUDA/libs/kuda/ops" ~/q8b-kuda/moe/engine/q4e.c $CORE $P/backend_vk.c -lm -lpthread -lvulkan -o $OUT/q4e
echo "built $OUT/q4e"
