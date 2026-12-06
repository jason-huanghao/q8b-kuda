#!/usr/bin/env bash
# build a standalone KUDA-Vulkan test program: SRC=port/test/xxx.c BIN=name bash scripts/build-kuda-test.sh
set -euo pipefail
R=~/q8b-kuda/src/ewokos; P=~/q8b-kuda/port; KUDA=$R/projects/kuda; OUT=~/q8b-kuda/build-llm-vk
CORE=$(ls $KUDA/libs/kuda/src/*.c | grep -vE '/(backend_ga10b|backend_orin|ga10b)\.c$')
cc -std=gnu99 -O2 -w -I"$KUDA/include" -I"$KUDA/libs/kuda/src" -I$P -I"$KUDA/libs/kuda/ops" ${SRC:?} $CORE $P/backend_vk.c -lm -lpthread -lvulkan -o $OUT/${BIN:?}
echo "built $OUT/$BIN"
