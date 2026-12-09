#!/usr/bin/env bash
# Full-model PAIRED check of NPU step N2: in one process, every KLD file is scored twice on the same positions - batched prefill with the NPU (all call
# classes) and batched prefill with the NPU off (Q4E_KLD_PAIR) - and the engine prints both means with standard errors, the paired difference with a
# bootstrap 95 % interval, and top-1 flips; per-position values go to logs/moe/quality/n2pair-<file>.tsv.  Question: is the N2 rise of the 512-token
# prefill KLD (0.0168 -> 0.0215 in separate runs) outside the noise?  ONE full run per boot (leak risk); ~15 minutes; ~23.5 GiB of GPU memory.
# No decode pass, no prompts (decode does not use the NPU; speed was measured in test-full-n2.sh).  Clock pinning does not matter for KLD.
# Needs: bash scripts/build-npu.sh; NPU=1 bash scripts/build-q4e.sh (-> build-llm-vk/q4e-npu).
set -euo pipefail; cd "$(dirname "$0")/.."
bash scripts/board-lock.sh take gpu 30 "full-model paired KLD, NPU step N2 (GPU+NPU)"
trap 'bash scripts/board-lock.sh release gpu' EXIT
if pgrep -f "test-backend-ops|ninja|llama-perplexity|llama-cli|llama-server" >/dev/null; then echo "another heavy job is running; not starting" >&2; pgrep -af "test-backend-ops|ninja|llama-" >&2; exit 1; fi
M=models/Qwen4-35B-A3B-Uncensored-AD-Q4_K_M.gguf; LOG=logs/moe/quality/q4e-vs-exact-n2-pair.log
Q4E_NPU=1 Q4E_KLD_PAIR=logs/moe/quality/n2pair ADSP_LIBRARY_PATH=$PWD/build-npu/dsp Q4E_GPU_HEAP_GB=24 LD_PRELOAD=$PWD/build-llm-vk/heapshim.so Q4E_MARGIN_GB=2 \
  bash scripts/gpu-run.sh build-llm-vk/q4e-npu $M build-vk-turnip/ops_vkk.q8b --mtp --draft-vocab moe/engine/draft-vocab.bin --ctx 12288 --cap-gb 24 \
  --kld logs/moe/quality/kld-exact-512.bin --kld logs/moe/quality/long/q4-sparse-4096.bin > $LOG 2>&1 || echo "run failed, see $LOG"
grep -E "^kld:|KLD RESULT|kld pair|lowest MemAvailable|gpu-run" $LOG | cut -c1-420
