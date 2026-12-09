#!/bin/bash
# Prompt-lookup drafts (Q4E_LOOKUP), 16 layers, GPU+NPU default build: plain vs MTP vs MTP+lookup on logs/moe/lookup/prompts.ids
# (code edit, JSON edit, table edit, prose control).  ids must stay identical to plain decode in every mode.  Log: logs/moe/lookup/l16-*.log
set -u; cd ~/q8b-kuda
M=models/Qwen4-35B-A3B-Uncensored-AD-Q4_K_M.gguf; B="build-llm-vk/q4e $M build-vk-turnip/ops_vkk.q8b --layers 16 --ctx 4096 --mtp --draft-vocab moe/engine/draft-vocab.bin --prompts logs/moe/lookup/prompts.ids --gen 256"
bash scripts/board-lock.sh take gpu 30 "prompt-lookup drafts, 16 layers" || exit 1
bash scripts/gpu-run.sh $B > logs/moe/lookup/l16-off.log 2>&1; echo "off rc=$?"
for ovr in 8 0 4; do Q4E_LOOKUP=1 Q4E_LK_OVR=$ovr bash scripts/gpu-run.sh $B > logs/moe/lookup/l16-lk-ovr$ovr.log 2>&1; echo "ovr$ovr rc=$?"; done
bash scripts/board-lock.sh release gpu
for f in logs/moe/lookup/l16-*.log; do echo "== $f"; grep -E "MTP pmin|PROMPTS TOTAL|lookup drafts" $f | sed 's/(x1.*vs plain)//' | cut -c1-200; done
