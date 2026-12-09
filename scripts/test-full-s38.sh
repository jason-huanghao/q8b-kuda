#!/usr/bin/env bash
# Full-model check of step 38 (two-stage output layer, default build with the NPU path on): ids must equal the N2 run (logs/moe/quality/q4e-vs-exact-n2.log)  ONE run per boot (leak risk); about 30 minutes; needs ~23.5 GiB
# of GPU memory, so nothing else heavy may run.  Start it only with the user's permission.
# Needs: bash scripts/build-npu.sh; bash scripts/build-q4e.sh; bash scripts/build-vk-ops-turnip.sh (q4_0p_gemv, lm_select, q8_0p_gemv_idx).
#   KLD vs exact F16 at 512 tokens (decode + batched prefill; below 2052 positions the selection keeps every key: only the PLE change counts)
#   KLD vs llama.cpp Q4 at 4096 tokens (logs/moe/quality/long/, scripts/kld-long-ref.sh; dense attention scored 0.0550 / 93.99 % against it);
#   speed and MTP-ids-identical on the step-32 prompt set (51 .. 10,000 tokens)
# Compare: diff <(grep -E "^gen [0-9]+: id" logs/moe/quality/q4e-vs-exact-n2.log) <(grep -E "^gen [0-9]+: id" $LOG)
set -euo pipefail; cd "$(dirname "$0")/.."
bash scripts/board-lock.sh take gpu 45 "full-model KLD + speed, step 38 (GPU+NPU)"
trap 'bash scripts/board-lock.sh release gpu' EXIT
if pgrep -f "test-backend-ops|ninja|llama-perplexity|llama-cli|llama-server" >/dev/null; then echo "another heavy job is running; not starting" >&2; pgrep -af "test-backend-ops|ninja|llama-" >&2; exit 1; fi
M=models/Qwen4-35B-A3B-Uncensored-AD-Q4_K_M.gguf; LOG=logs/moe/quality/q4e-vs-exact-s38${Q4E_LM4:+-lm$Q4E_LM4}.log   # Q4E_LM4=0 (env): exact full head
Q4E_GPU_HEAP_GB=24 LD_PRELOAD=$PWD/build-llm-vk/heapshim.so Q4E_MARGIN_GB=2 bash scripts/gpu-run.sh build-llm-vk/q4e $M build-vk-turnip/ops_vkk.q8b \
  --mtp --draft-vocab moe/engine/draft-vocab.bin --ctx 12288 --cap-gb 24 \
  --kld logs/moe/quality/kld-exact-512.bin --kld logs/moe/quality/long/q4-sparse-4096.bin --kld-both \
  --prompts logs/moe/attn/prompts-s32.ids --gen 128 > $LOG 2>&1 || echo "run failed, see $LOG"
grep -E "^kld:|KLD RESULT|^PROMPT|lowest MemAvailable|gpu-run|^lm4|^npu" $LOG | cut -c1-220
