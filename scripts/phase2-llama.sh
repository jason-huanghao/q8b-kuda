#!/usr/bin/env bash
# Phase-2 llama.cpp baselines per PROTOCOL.md.  usage: phase2-llama.sh cpu|vk [threads]
set -euo pipefail
B=${1:?cpu|vk}; T=${2:-4}; M=~/q8b-kuda/models/qwen3-4b.gguf; cd ~/q8b-kuda
echo "3605803b982cb64aead44f6c1b2ae36e3acdb41d8e46c8a94c6533bc4c67e597  $M" | sha256sum -c - >/dev/null || { echo "MODEL SHA MISMATCH"; exit 2; }
if [ $B = cpu ]; then BIN=build-llama-cpu/bin/llama-bench; ARGS="-ngl 0 -t $T"; TAG=cpu-t$T; else BIN=build-llama-vk/bin/llama-bench; ARGS="-ngl 99 -t 1"; TAG=vk; fi
L=logs/phase2; mkdir -p $L
D0=$(dmesg | grep -ciE 'gpu fault|hangcheck' || true)
for run in 0 1 2 3 4 5; do   # run 0 = discarded warm-up
  [ $run = 1 ] || true
  bash scripts/env-snapshot.sh > $L/$TAG-run$run.snap
  /usr/bin/time -f "wall_s=%e maxrss_kb=%M" -o $L/$TAG-run$run.time $BIN -m $M -p 512 -n 128 -r 1 $ARGS -o json > $L/$TAG-run$run.json 2> $L/$TAG-run$run.err || echo "run $run failed"
  python3 -I - $L/$TAG-run$run.json <<'PY'
import json,sys
d=json.load(open(sys.argv[1]))
print(sys.argv[1].split('/')[-1], {("pp" if r["n_prompt"] else "tg")+str(r["n_prompt"] or r["n_gen"]): round(r["avg_ts"],3) for r in d})
PY
done
echo "dmesg gpu events during runs: $(( $(dmesg | grep -ciE 'gpu fault|hangcheck' || true) - D0 ))"
