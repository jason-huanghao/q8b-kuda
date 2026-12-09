#!/usr/bin/env bash
# Full-model check of prompt-lookup drafts (Q4E_LOOKUP): one process runs plain, MTP and MTP + lookup (Q4E_PMIN_LIST=0.5,0.5L) on
# logs/moe/lookup/prompts-full.ids (the 4 lookup prompts + the 3 short step-32 chat prompts), 256 tokens each; ids must stay identical.  No KLD: the
# lookup only chooses which token the 2-token verify checks, the logits are those of the MTP path.  One full run per boot (GPU memory leak); it holds ~22 GiB
# of GPU memory, so nothing else heavy may run.  Start it only with the user's permission.
# Needs: bash scripts/build-npu.sh; bash scripts/build-q4e.sh; bash scripts/build-vk-ops-turnip.sh (q4_0p_gemv, lm_select, q8_0p_gemv_idx).
set -euo pipefail; cd "$(dirname "$0")/.."
bash scripts/board-lock.sh take gpu 45 "full-model prompt-lookup A/B"
trap 'bash scripts/board-lock.sh release gpu' EXIT
if pgrep -f "test-backend-ops|ninja|llama-perplexity|llama-cli|llama-server" >/dev/null; then echo "another heavy job is running; not starting" >&2; pgrep -af "test-backend-ops|ninja|llama-" >&2; exit 1; fi
M=models/Qwen4-35B-A3B-Uncensored-AD-Q4_K_M.gguf; LOG=logs/moe/lookup/full-lookup.log
Q4E_PMIN_LIST=0.5,0.5L Q4E_GPU_HEAP_GB=24 LD_PRELOAD=$PWD/build-llm-vk/heapshim.so Q4E_MARGIN_GB=2 bash scripts/gpu-run.sh build-llm-vk/q4e $M build-vk-turnip/ops_vkk.q8b \
  --mtp --draft-vocab moe/engine/draft-vocab.bin --ctx 12288 --cap-gb 24 \
  --prompts logs/moe/lookup/prompts-full.ids --gen 256 > $LOG 2>&1 || echo "run failed, see $LOG"
grep -E "^kld:|KLD RESULT|^PROMPT|lowest MemAvailable|gpu-run|^lm4|^npu" $LOG | cut -c1-220
