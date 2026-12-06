#!/usr/bin/env bash
# Builds moe/tools/dump_tensors against the pinned llama.cpp CPU build (build-llama-cpu).
set -euo pipefail
cd ~/q8b-kuda
g++ -O2 -std=c++17 -Wno-deprecated-declarations moe/tools/dump_tensors.cpp -o build-llama-cpu/bin/dump_tensors \
  -Isrc/llama.cpp/include -Isrc/llama.cpp/ggml/include -Isrc/llama.cpp/common -Isrc/llama.cpp/vendor \
  -Lbuild-llama-cpu/bin -lllama-common -lllama -lggml -lggml-base -lggml-cpu -Wl,-rpath,'$ORIGIN'
echo BUILD-DONE
