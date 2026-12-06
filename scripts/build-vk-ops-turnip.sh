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
# MoE-target kernels (Qwen4 dense weights are Q8_0, repacked unit-planar at load time: port/q8_0_repack.h). gen_q8_0.py (original GGML layout) measured 25 GB/s: kept for the record, not in the image.
python3 -I port/native/gen_q8_0p.py port/native/q8_0p_gemv.comp ${Q8PCFG:-16 6 128 1}      # large matrices
python3 -I port/native/gen_q8_0p.py port/native/q8_0p_gemv_tk.comp ${Q8TKCFG:-16 4 64 4}   # few rows, tall K (hc_*_down_inject 260 x 8192)
for k in q8_0p_gemv q8_0p_gemv_tk; do cp $V/src/q4k_gemv.comp $V/src/$k.comp; done
# (fp32-activation multi-token Q8_0 GEMMs gen_q8_0m.py / gen_q8_0t.py: measured 130-190 GFLOP/s, superseded by the int8-dot GEMM below, not in the image)
python3 -I port/native/gen_q8_0d.py port/native/q8_0p_gemm_i8.comp ${Q8DCFG:-4 16 64}   # int8-dot multi-token GEMM (prefill)
python3 -I port/native/gen_q4k_moe.py port/native/q4k_moe_gemv.comp ${Q4MCFG:-4 128} q4   # expert-indexed Q4_K (clone of the 4-pointer attention record)
python3 -I port/native/gen_q4k_moe.py port/native/q5k_moe_gemv.comp ${Q5MCFG:-4 128} q5   # expert-indexed Q5_K
# (pair-mode gate+up kernels: generator option 'pair', measured slower, not in the image - see RESULTS.md)
python3 -I port/native/gen_q6k_moe.py port/native/q6k_moe_gemv.comp ${Q6MCFG:-8 128}   # expert-indexed Q6_K on the unit-planar repack (port/q6k_repack.h)
for k in q8_quant q8_0p_gemm_i8 q4k_moe_gemv q5k_moe_gemv q6k_moe_gemv router_topk hc_norm hc_gate_mix hc_combine gdn_pre gdn_delta gdn_post qsa_prep qsa_gate moe_act moe_combine; do cp $V/src/attention_decode_gqa.comp $V/src/$k.comp; done
EXTRA="$EXTRA,q8_quant:attention_decode_gqa,q8_0p_gemm_i8:attention_decode_gqa,attention_decode_gqa_t:attention_decode_gqa,attention_decode_gqa_c:attention_decode_gqa,q8_0p_gemv:q4k_gemv,q8_0p_gemv_tk:q4k_gemv,q4k_moe_gemv:attention_decode_gqa,q5k_moe_gemv:attention_decode_gqa,q6k_moe_gemv:attention_decode_gqa,router_topk:attention_decode_gqa,hc_norm:attention_decode_gqa,hc_gate_mix:attention_decode_gqa,hc_combine:attention_decode_gqa,gdn_pre:attention_decode_gqa,gdn_delta:attention_decode_gqa,gdn_post:attention_decode_gqa,qsa_prep:attention_decode_gqa,qsa_gate:attention_decode_gqa,moe_act:attention_decode_gqa,moe_combine:attention_decode_gqa"
EXTRA_KERNELS="${EXTRA#,}" python3 -I port/convert_shaders.py $V/src build-ewok-gen/ops.json $V/out | tail -1
cp $V/out/ops.vkk $V/ops_vkk.q8b; ls -l $V/ops_vkk.q8b
