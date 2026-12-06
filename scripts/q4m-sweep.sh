#!/usr/bin/env bash
# usage: q4m-sweep.sh "R TH" ...  -> expert-indexed Q4_K GEMV timing for the gate/up (512x2048 shared x) and down (2048x512 per-slot x) shapes, 8 slots of 32 experts
set -uo pipefail; cd ~/q8b-kuda
for cfg in "$@"; do
  Q4MCFG="$cfg" bash scripts/build-vk-ops-turnip.sh > /tmp/claude-1000/s/718173635959/scratchpad/q4mbuild.log 2>&1 || { echo "cfg [$cfg] BUILD FAIL"; continue; }
  for sh in "512 2048 1" "2048 512 0"; do set -- $sh
    ev0=$(dmesg 2>/dev/null | grep -ci "hangcheck\|gpu fault\|recovery")
    out=$(cd build-llm-vk && KUDA_VK_PROF=1 ./q4kmoe_test ../build-vk-turnip/ops_vkk.q8b $1 $2 32 8 $3 300 $cfg 2>&1)
    ev=$(( $(dmesg 2>/dev/null | grep -ci 'hangcheck\|gpu fault\|recovery') - ev0 ))
    us=$(echo "$out" | grep -a "PROF kernel q4k_moe" | sed 's/.*avg= *\([0-9.]*\) us.*/\1/'); mb=$(echo "$out" | grep -a "bytes read" | awk '{print $5}')
    echo "cfg [$cfg] rpe=$1 K=$2: ${us} us  $(python3 -c "print('%.1f GB/s'%($mb/$us*1000))" 2>/dev/null)  $(echo "$out" | grep -ao 'PASS\|FAIL' | head -1) gpu_events=$ev"
  done
done
