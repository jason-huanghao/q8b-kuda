#!/usr/bin/env bash
set -euo pipefail
cd ~/q8b-kuda/src
if [ ! -d ewokos ]; then git clone --no-checkout https://github.com/MisaZhu/ewokos.git; fi
cd ewokos && git checkout -q c409974 && git submodule update --init
echo "ewokos: $(git rev-parse --short HEAD)"; git submodule status
cd ..
if [ ! -d llama.cpp ]; then git clone https://github.com/ggml-org/llama.cpp.git; fi
echo "llama.cpp: $(git -C llama.cpp rev-parse HEAD) $(git -C llama.cpp log -1 --format=%cd)"
