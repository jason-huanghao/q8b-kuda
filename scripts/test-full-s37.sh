#!/usr/bin/env bash
# Full-model check of steps 36-37 (QSA indexer: split-K decode kernel, shared-memory selection, tiled prefill GEMM) + A2.  ONE run per boot (leak risk); about 30 minutes; needs ~23.5 GiB
# of GPU memory, so nothing else heavy may run.  Start it only with the user's permission.
#   KLD vs exact F16 at 512 tokens (decode + batched prefill; below 2052 positions the selection keeps every key: only the PLE change counts)
#   KLD vs llama.cpp Q4 at 4096 tokens (logs/moe/quality/long/, scripts/kld-long-ref.sh; dense attention scored 0.0550 / 93.99 % against it);
#   Q4E_KLD_DENSE=1 adds a third pass per file with dense QSA attention (A2: does the sparse selection change the result at all?)
#   speed and MTP-ids-identical on the step-32 prompt set (51 .. 10,000 tokens)
set -euo pipefail; cd "$(dirname "$0")/.."
bash scripts/board-lock.sh take gpu 60 "full-model KLD + speed, steps 36-37 + A2"
trap 'bash scripts/board-lock.sh release gpu' EXIT
if pgrep -f "test-backend-ops|ninja|llama-perplexity|llama-cli|llama-server" >/dev/null; then echo "another heavy job is running; not starting" >&2; pgrep -af "test-backend-ops|ninja|llama-" >&2; exit 1; fi
M=models/Qwen4-35B-A3B-Uncensored-AD-Q4_K_M.gguf; LOG=logs/moe/quality/q4e-vs-exact-s37.log
Q4E_NPU=0 Q4E_KLD_DENSE=1 Q4E_GPU_HEAP_GB=24 LD_PRELOAD=$PWD/build-llm-vk/heapshim.so Q4E_MARGIN_GB=2 bash scripts/gpu-run.sh build-llm-vk/q4e $M build-vk-turnip/ops_vkk.q8b \
  --mtp --draft-vocab moe/engine/draft-vocab.bin --ctx 12288 --cap-gb 24 \
  --kld logs/moe/quality/kld-exact-512.bin --kld logs/moe/quality/long/q4-sparse-4096.bin --kld-both \
  --prompts logs/moe/attn/prompts-s32.ids --gen 128 > $LOG 2>&1 || echo "run failed, see $LOG"
grep -E "^kld:|KLD RESULT|^PROMPT|lowest MemAvailable|gpu-run" $LOG | cut -c1-220
