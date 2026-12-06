#!/usr/bin/env bash
# Builds the qwen4exp engine: moe/engine/q4e.c -> build-llm-vk/q4e
set -euo pipefail
R=~/q8b-kuda/src/ewokos; P=~/q8b-kuda/port; KUDA=$R/projects/kuda; OUT=~/q8b-kuda/build-llm-vk
CORE=$(ls $KUDA/libs/kuda/src/*.c | grep -vE '/(backend_ga10b|backend_orin|ga10b)\.c$')
cc -std=gnu99 -O2 -w -I"$KUDA/include" -I"$KUDA/libs/kuda/src" -I$P -I"$KUDA/libs/kuda/ops" ~/q8b-kuda/moe/engine/q4e.c $CORE $P/backend_vk.c -lm -lpthread -lvulkan -o $OUT/q4e
echo "built $OUT/q4e"
