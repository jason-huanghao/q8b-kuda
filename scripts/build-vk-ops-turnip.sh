#!/usr/bin/env bash
# Builds the Turnip-tuned KVK1 image: author's shaders + regenerated GEMV variants from port/turnip-gemv.cfg -> build-vk-turnip/ops_vkk.q8b
set -euo pipefail; cd ~/q8b-kuda
S=src/ewokos/hardwares/qcom/8gen3/system/libs/kuda; V=build-vk-turnip; rm -rf $V; mkdir -p $V/src; cp $S/shaders/*.comp $V/src/
EXTRA=""
while read kind w r ks th file clone; do
  GEMV_TH=$th python3 -I port/gen_gemv_th.py $kind $w $r $V/src/$file.comp $ks
  [ -n "${clone:-}" ] && EXTRA="$EXTRA,$file:$clone"
done < <(grep -vE '^\s*(#|$)' port/turnip-gemv.cfg)
for k in t c; do cp $V/src/attention_decode_gqa.comp $V/src/attention_decode_gqa_$k.comp; done   # placeholder text; port/native/*.comp replaces it
EXTRA="$EXTRA,attention_decode_gqa_t:attention_decode_gqa,attention_decode_gqa_c:attention_decode_gqa"
EXTRA_KERNELS="${EXTRA#,}" python3 -I port/convert_shaders.py $V/src build-ewok-gen/ops.json $V/out | tail -1
cp $V/out/ops.vkk $V/ops_vkk.q8b; ls -l $V/ops_vkk.q8b
