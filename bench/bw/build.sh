#!/usr/bin/env bash
set -euo pipefail; cd "$(dirname "$0")"
for s in read_sum copy; do glslc --target-env=vulkan1.2 -O shaders/$s.comp -o shaders/$s.spv; spirv-val shaders/$s.spv; done
gcc -O2 -o vk_bw vk_bw.c -lvulkan -lm
gcc -O2 -o cpu_bw cpu_bw.c -lpthread
echo built
