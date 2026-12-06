#!/usr/bin/env bash
# KUDA-Vulkan decode speed per PROTOCOL.md: 1 warm-up + 5 runs, external wall clock AND program tok/s. 128 greedy tokens from the fixed prompt ids.
set -euo pipefail; cd ~/q8b-kuda
echo "3605803b982cb64aead44f6c1b2ae36e3acdb41d8e46c8a94c6533bc4c67e597  models/qwen3-4b.gguf" | sha256sum -c - >/dev/null || { echo "MODEL SHA MISMATCH"; exit 2; }
L=logs/phase5; mkdir -p $L
spec=$(grep '^prompt:' logs/correct/ref-prompt.ids | sed 's/prompt: *//; s/ /,/g')
D0=$(dmesg | grep -ciE 'gpu fault|hangcheck' || true)
for run in 0 1 2 3 4 5; do
  bash scripts/env-snapshot.sh > $L/kuda-run$run.snap
  (cd build-llm-vk && python3 -I ../scripts/timeit.py ../$L/kuda-run$run.time ./llm_vk --gen-ids ../models/qwen3-4b.gguf "$spec" 128 --cubin ops_vkk.q8b --ctx 2048 --temp 0 > ../$L/kuda-run$run.out 2> ../$L/kuda-run$run.err) || echo "run $run failed"
  echo "run$run: $(grep genids $L/kuda-run$run.out | cut -c1-120) | $(cat $L/kuda-run$run.time)"
done
echo "dmesg gpu events during runs: $(( $(dmesg | grep -ciE 'gpu fault|hangcheck' || true) - D0 ))"
