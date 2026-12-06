#!/usr/bin/env bash
# Official Phase-1 bandwidth run. Requires pinned clocks (scripts/pin-clocks.sh pin) and an idle desktop.
set -euo pipefail
cd ~/q8b-kuda; L=logs/phase1; mkdir -p $L
D0=$(dmesg | grep -ciE 'gpu fault|hangcheck' || true)
{ bash scripts/env-snapshot.sh
  for g in 1024 4096 16384; do echo "### vk_bw hv groups=$g"; for rep in 1 2 3; do echo "rep $rep"; (cd bench/bw && ./vk_bw Turnip hv $g); done; done
  bash scripts/env-snapshot.sh
  for t in 1 4 8; do echo "### cpu_bw threads=$t"; for rep in 1 2 3; do echo "rep $rep"; bench/bw/cpu_bw $t 512; done; done
  bash scripts/env-snapshot.sh
} 2>&1 | tee $L/bandwidth-$(date +%H%M%S).txt
echo "dmesg gpu events during run: $(( $(dmesg | grep -ciE 'gpu fault|hangcheck' || true) - D0 ))"
