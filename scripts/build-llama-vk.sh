#!/usr/bin/env bash
set -euo pipefail
cd ~/q8b-kuda/src/llama.cpp && git checkout -q "$(cat ~/q8b-kuda/notes/llama.cpp.pin)"
cmake -S . -B ~/q8b-kuda/build-llama-vk -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=ON -DGGML_VULKAN=ON -DLLAMA_CURL=OFF
cmake --build ~/q8b-kuda/build-llama-vk -j8
echo BUILD-DONE
