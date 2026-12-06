#!/usr/bin/env bash
# Driver: evict page cache for the model (cold first run), then each config. Output summary to logs/phase2/driver.log
cd ~/q8b-kuda; M=models/qwen3-4b.gguf; mkdir -p logs/phase2
for cfg in "cpu 4" "cpu 6" "cpu 8" "vk 1"; do
  dd if=$M iflag=nocache count=0 status=none 2>/dev/null || true   # evict model from page cache
  echo "=== $cfg $(date -Is)"; bash scripts/phase2-llama.sh $cfg
done
echo ALLDONE
