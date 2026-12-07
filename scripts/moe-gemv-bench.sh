#!/usr/bin/env bash
# usage: moe-gemv-bench.sh [ITERS]  -> times every decode expert GEMV shape of Qwen4-35B-A3B with the CURRENT image (build-vk-turnip/ops_vkk.q8b):
#   gate+up fused (rpe 512, K 2048, shared x) for Q4_K and Q5_K, down (rpe 2048, K 512, per-slot x) for Q4_K, Q5_K, Q6_K; 8 slots of 32 experts.
# ITERS defaults to 3000: shorter runs finish before the GPU governor (simple_ondemand) ramps to 690 MHz and read ~30 % slow.
# Configs come from the env used for the build ("R TH": Q4MCFG/Q5MCFG gate+up bp4, Q4DCFG/Q5DCFG down bp2, Q6MCFG; defaults as in build-vk-ops-turnip.sh).
set -uo pipefail; cd ~/q8b-kuda/build-llm-vk
N=${1:-3000}; I=../build-vk-turnip/ops_vkk.q8b; c4=(${Q4MCFG:-8 64}); c5=(${Q5MCFG:-8 64}); d4=(${Q4DCFG:-8 128}); d5=(${Q5DCFG:-8 128}); c6=(${Q6MCFG:-8 128})
run(){ local name=$1; shift; out=$(bash ../scripts/gpu-run.sh -n 3 -- "$@" 2>&1); us=$(echo "$out" | grep -a "PROF kernel" | sed 's/.*avg= *\([0-9.]*\) us.*/\1/'); mb=$(echo "$out" | grep -a "bytes read" | awk '{print $5}')
  echo "$name: $(echo "$out" | grep -ao 'PASS\|FAIL' | head -1) ${us} us  $(python3 -c "print('%.1f GB/s'%($mb/$us*1000))" 2>/dev/null || echo '? GB/s')"; }
export KUDA_VK_PROF=1
run "q4 gate+up" env Q4K_BP=4 ./q4kmoe_test $I 512 2048 32 8 1 $N ${c4[0]} ${c4[1]} 1
run "q5 gate+up" env Q4K_BP=4 ./q4kmoe_test $I 512 2048 32 8 1 $N ${c5[0]} ${c5[1]} 1 q5
run "q4 down   " env Q4K_BP=2 KNAME=q4k_moe_dn ./q4kmoe_test $I 2048 512 32 8 0 $N ${d4[0]} ${d4[1]} 0
run "q5 down   " env Q4K_BP=2 KNAME=q5k_moe_dn ./q4kmoe_test $I 2048 512 32 8 0 $N ${d5[0]} ${d5[1]} 0 q5
run "q6 down   " ./q6kmoe_test $I 2048 512 32 8 0 $N ${c6[0]} ${c6[1]}
