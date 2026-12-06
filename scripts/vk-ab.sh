#!/usr/bin/env bash
# usage: vk-ab.sh LABEL [HOOK.py]  -> converts shaders with the hook into build-variants/LABEL, runs a profiled 64-token decode, prints Q4K/Q6K kernel timings.
set -euo pipefail; cd ~/q8b-kuda
L=$1; H=${2:-}; O=build-variants/$L; mkdir -p $O
CONVERT_HOOK=$H python3 -I port/convert_shaders.py ${SHADER_SRC:-src/ewokos/hardwares/qcom/8gen3/system/libs/kuda/shaders} build-ewok-gen/ops.json $O > $O/convert.log 2>&1 || { tail -20 $O/convert.log; exit 1; }
cp $O/ops.vkk $O/ops_vkk.q8b
cd build-llm-vk
KUDA_VK_PROF=1 ./llm_vk_prof --gen ../models/qwen3-4b.gguf --cubin ../$O/ops_vkk.q8b --prompt "Count from 1 to 30 separated by commas." --tokens ${TOK:-64} --temp 0 --ignore-eos --ctx 512 > ../$O/run.out 2> ../$O/run.err
grep -a "prompt tok" ../$O/run.out | cut -c1-140
h=$(grep -av "prompt tok" ../$O/run.out | grep -av "^llm:" | md5sum | cut -c1-8); [ -f ../build-variants/base/text.md5 ] && b=$(cat ../build-variants/base/text.md5) || b=none
echo "$h" > ../$O/text.md5; [ "$h" = "$b" ] && echo "TEXT == base ($h)" || echo "TEXT DIFFERS from base (this $h, base $b)"
grep -aE "PROF kernel (q4k|q6k)" ../$O/run.err | cut -c1-140 | head -${TOP:-7}
