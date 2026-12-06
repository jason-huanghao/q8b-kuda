#!/usr/bin/env bash
# Phase 6 soak: ~30 min of back-to-back long greedy generations (1900 tokens/process, ctx 2048) on KUDA-Vulkan.
# Per run: ids hash (determinism), decode tok/s, new dmesg GPU events, temps. Any GPU event is logged with context.
set -uo pipefail; cd ~/q8b-kuda
echo "3605803b982cb64aead44f6c1b2ae36e3acdb41d8e46c8a94c6533bc4c67e597  models/qwen3-4b.gguf" | sha256sum -c - >/dev/null || { echo "MODEL SHA MISMATCH"; exit 2; }
L=${SOAK_DIR:-logs/phase6}; mkdir -p $L
spec=$(grep '^prompt:' logs/correct/ref-prompt.ids | sed 's/prompt: *//; s/ /,/g')
END=$(( $(date +%s) + ${SOAK_SECONDS:-1800} )); i=0
D0=$(dmesg | grep -ciE 'gpu fault|hangcheck|msm.*error' || true)
echo "start $(date -Is) baseline_gpu_events=$D0"
while [ $(date +%s) -lt $END ]; do
  i=$((i+1)); B=$(dmesg | grep -ciE 'gpu fault|hangcheck|msm.*error' || true)
  (cd build-llm-vk && ./llm_vk --gen-ids ../models/qwen3-4b.gguf "$spec" 1900 --cubin ${CUBIN:-ops_vkk.q8b} --ctx 2048 --temp 0 > ../$L/soak-$i.out 2> ../$L/soak-$i.err); rc=$?
  A=$(dmesg | grep -ciE 'gpu fault|hangcheck|msm.*error' || true)
  h=$(grep '^ids:' $L/soak-$i.out | sha256sum | cut -c1-12)
  echo "run$i rc=$rc ids_hash=$h $(grep genids $L/soak-$i.out | cut -c1-90) new_gpu_events=$((A-B)) $(grep -o 'gpuss-0-thermal=[0-9]*C' <(bash scripts/env-snapshot.sh))"
  if [ $((A-B)) -ne 0 ]; then dmesg | tail -40 > $L/soak-$i.dmesg; fi
done
echo "end $(date -Is) runs=$i total_new_gpu_events=$(( $(dmesg | grep -ciE 'gpu fault|hangcheck|msm.*error' || true) - D0 ))"
