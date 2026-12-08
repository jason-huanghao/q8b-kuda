#!/usr/bin/env bash
# Long-context references from llama.cpp CPU (Q4 model): (1) the real model (QSA sparse selection, top_k 2048) saved as logits,
# (2) the same with top_k so large that every pool is kept (= dense attention, what q4e computes), scored against (1).
# usage: kld-long-ref.sh [CTX [CHUNKS]]   (corpus logs/moe/quality/long/corpus-long.txt)
set -euo pipefail
cd "$(dirname "$0")/.."
CTX=${1:-4096}; CH=${2:-2}; D=logs/moe/quality/long; B=build-llama-cpu/bin
M=models/Qwen4-35B-A3B-Uncensored-AD-Q4_K_M.gguf
run() { LD_LIBRARY_PATH=$B bash scripts/memguard-run.sh -f 2.5 -n 8 -- $B/llama-perplexity -m $M -f $D/corpus-long.txt -c $CTX -b 512 -ub 512 --chunks $CH --no-repack "$@"; }
run --save-all-logits $D/q4-sparse-$CTX.bin > $D/q4-sparse-$CTX.log 2>&1
run --override-kv qwen4exp.attention.indexer.top_k=int:1000000 --kl-divergence --kl-divergence-base $D/q4-sparse-$CTX.bin > $D/q4-dense-vs-sparse-$CTX.log 2>&1
