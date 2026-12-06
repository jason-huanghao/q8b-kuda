#!/usr/bin/env bash
# Builds llama.cpp at the pinned commit: CPU-only and Vulkan variants.
set -euo pipefail
cd ~/q8b-kuda/src/llama.cpp
PIN=$(cat ~/q8b-kuda/notes/llama.cpp.pin)
git checkout -q "$PIN"
cmake -S . -B ~/q8b-kuda/build-llama-cpu -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=ON -DGGML_VULKAN=OFF -DLLAMA_CURL=OFF
cmake --build ~/q8b-kuda/build-llama-cpu -j8
cmake -S . -B ~/q8b-kuda/build-llama-vk -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=ON -DGGML_VULKAN=ON -DLLAMA_CURL=OFF
cmake --build ~/q8b-kuda/build-llama-vk -j8
echo BUILD-DONE
