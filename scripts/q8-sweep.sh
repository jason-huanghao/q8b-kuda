#!/usr/bin/env bash
# usage: q8-sweep.sh ROWS K "LG R TH" ...   -> avg us/launch and GB/s per config (synthetic data, GPU timestamps)
set -uo pipefail; cd ~/q8b-kuda
rows=$1; K=$2; shift 2
for cfg in "$@"; do
  Q8PCFG="$cfg" bash scripts/build-vk-ops-turnip.sh > /tmp/claude-1000/s/718173635959/scratchpad/q8build.log 2>&1 || { echo "cfg [$cfg] BUILD FAIL"; tail -3 /tmp/claude-1000/s/718173635959/scratchpad/q8build.log; continue; }
  ev0=$(dmesg 2>/dev/null | grep -ci "hangcheck\|gpu fault\|recovery")
  out=$(cd build-llm-vk && KUDA_VK_PROF=1 ./q8gemv_test ../build-vk-turnip/ops_vkk.q8b $rows $K 300 ${KN:-q8_0p_gemv} 2>&1)
  ev=$(( $(dmesg 2>/dev/null | grep -ci 'hangcheck\|gpu fault\|recovery') - ev0 ))
  us=$(echo "$out" | grep -a "PROF kernel ${KN:-q8_0p_gemv}" | sed 's/.*avg= *\([0-9.]*\) us.*/\1/'); mb=$(echo "$out" | grep -a "bytes per launch" | awk '{print $4}')
  ok=$(echo "$out" | grep -ao "PASS\|FAIL" | head -1)
  echo "cfg [$cfg] rows=$rows K=$K: ${us} us  $(python3 -c "print('%.1f GB/s'%($mb/$us*1000))" 2>/dev/null)  $ok gpu_events=$ev"
done
