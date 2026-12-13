#!/usr/bin/env bash
# Builds the Turnip-tuned KVK1 image: author's shaders + regenerated GEMV variants from port/turnip-gemv.cfg -> build-vk-turnip/ops_vkk.q8b
set -euo pipefail; cd ~/q8b-kuda
S=src/ewokos/hardwares/qcom/8gen3/system/libs/kuda; V=${VKDIR:-build-vk-turnip}; rm -rf $V; mkdir -p $V/src; cp $S/shaders/*.comp $V/src/
EXTRA=""
while read kind w r ks th file clone; do
  GEMV_TH=$th python3 -I port/gen_gemv_th.py $kind $w $r $V/src/$file.comp $ks
  [ -n "${clone:-}" ] && EXTRA="$EXTRA,$file:$clone"
done < <(grep -vE '^\s*(#|$)' port/turnip-gemv.cfg)
for k in t c; do cp $V/src/attention_decode_gqa.comp $V/src/attention_decode_gqa_$k.comp; done   # placeholder text; port/native/*.comp replaces it
# MoE-target kernels (Qwen4 dense weights are Q8_0, repacked unit-planar at load time: port/q8_0_repack.h). gen_q8_0.py (original GGML layout) measured 25 GB/s: kept for the record, not in the image.
python3 -I port/native/gen_q8_0p.py port/native/q8_0p_gemv.comp ${Q8PCFG:-16 8 128 4}      # all decode GEMVs with K >= 2048 (step 14 sweep: 4 unit segments per row, 8 rows per thread)
python3 -I port/native/gen_q8_0p.py port/native/q8_0p_gemv_s2.comp ${Q8S2CFG:-16 8 128 2}  # K <= 1024 (shared-expert down, K=512): only 2 units per row
python3 -I port/native/gen_q8_0p_moe.py port/native/q8_0p_moe_gemv.comp ${Q8MOECFG:-16 8 128 4}   # expert-indexed Q8_0 (MTP block blk.40 experts)
python3 -I port/native/gen_q8_0p.py port/native/q8_0p_gemv_tk.comp ${Q8TKCFG:-16 4 64 4}   # few rows, tall K (hc_*_down_inject 260 x 8192)
python3 -I port/native/gen_q8_0p.py port/native/q8_0p_gemv_v2.comp ${Q8V2CFG:-16 8 128 4 2}   # 2-vector decode GEMV (MTP verify)
# step 38, two-stage output layer: approximate 4-bit head (1 and 2 vectors), candidate list, exact Q8_0 rescoring of the listed rows (same LG/S as q8_0p_gemv: bit-identical rows)
python3 -I port/native/gen_q4_0p.py port/native/q4_0p_gemv.comp ${Q4HCFG:-8 8 128 4}
python3 -I port/native/gen_q4_0p.py port/native/q4_0p_gemv_v2.comp ${Q4HCFG:-8 8 128 4} 2
python3 -I port/native/gen_q8_0p.py port/native/q8_0p_gemv_idx.comp 16 1 64 4 1 idx
python3 -I port/native/gen_q6_0p.py port/native/q6_0p_gemv.comp ${Q6PCFG:-8 8 128 4}   # step C: 6-bit dense GEMV (requantized from Q8_0 at load)
python3 -I port/native/gen_q6_0p.py port/native/q6_0p_gemv_v2.comp ${Q6PCFG:-8 8 128 4} 2   # 2-vector (MTP verify)
python3 -I port/native/gen_q6_0d.py port/native/q6_0p_gemm_i8.comp ${Q6DCFG:-8 8 64}   # int8-dot multi-token GEMM on q6_0p (prefill batches the NPU does not take)
for k in q8_0p_gemv q8_0p_gemv_s2 q8_0p_gemv_tk q8_0p_gemv_v2 q4_0p_gemv q4_0p_gemv_v2 q6_0p_gemv q6_0p_gemv_v2; do cp $V/src/q4k_gemv.comp $V/src/$k.comp; done
# (fp32-activation multi-token Q8_0 GEMMs gen_q8_0m.py / gen_q8_0t.py: measured 130-190 GFLOP/s, superseded by the int8-dot GEMM below, not in the image)
if [ -n "${Q8D_SRC:-}" ]; then cp "$Q8D_SRC" port/native/q8_0p_gemm_i8.comp; else python3 -I port/native/gen_q8_0d.py port/native/q8_0p_gemm_i8.comp ${Q8DCFG:-8 8 64 2}; fi   # int8-dot multi-token GEMM (prefill); Q8D_SRC=FILE: experiment with another kernel
python3 -I port/native/gen_q8_0k1.py port/native/q8_0p_gemm_k1.comp ${Q8K1CFG:-2 2 16 4}   # K = 256 multi-token GEMM (HC up-projection), bit-identical to q8_0p_gemm_i8 (step 29)
for spec in 'q4 gu' 'q5 gu' 'q4 dn' 'q5 dn' 'q6 dn'; do set -- $spec; python3 -I port/native/gen_moe_i8.py port/native/moe_$1_$2_i8.comp $1 $2 ${MOEI8CFG:-4 8 64}; done   # expert-grouped int8 GEMMs (prefill)
# expert-indexed Q4_K/Q5_K (clones of the 4-pointer attention record). Gate+up (K 2048): bp4 R8 TH64 = 16 rows per workgroup;
# down (K 512): bp2 R8 TH128 = 64 rows per workgroup. moe/engine/q4e.c hard-codes these launch shapes (MOE_GU_*, MOE_DN_*).
python3 -I port/native/gen_q4k_moe.py port/native/q4k_moe_gemv.comp ${Q4MCFG:-8 64} q4 bp4
python3 -I port/native/gen_q4k_moe.py port/native/q5k_moe_gemv.comp ${Q5MCFG:-8 64} q5 bp4
python3 -I port/native/gen_q4k_moe.py port/native/q4k_moe_dn.comp ${Q4DCFG:-8 128} q4 bp2
python3 -I port/native/gen_q4k_moe.py port/native/q5k_moe_dn.comp ${Q5DCFG:-8 128} q5 bp2
# MTP verify (2 tokens): each expert routed for both tokens is read once (items from moe_pair.comp); same per-token arithmetic as above
python3 -I port/native/gen_q4k_moe.py port/native/q4k_moe_gemv2.comp ${Q4M2CFG:-8 64} q4 bp4 tok2
python3 -I port/native/gen_q4k_moe.py port/native/q5k_moe_gemv2.comp ${Q5M2CFG:-8 64} q5 bp4 tok2
python3 -I port/native/gen_q4k_moe.py port/native/q5k_moe_dn2.comp ${Q5D2CFG:-8 128} q5 bp2 tok2
# (pair-mode gate+up kernels: generator option 'pair', measured slower, not in the image - see RESULTS.md)
python3 -I port/native/gen_q6k_moe.py port/native/q6k_moe_gemv.comp ${Q6MCFG:-8 128}   # expert-indexed Q6_K on the unit-planar repack (port/q6k_repack.h)
# IQ expert types (AtomicChat IQ3_S / IQ2_XS quants): one expert-indexed GEMV per type for gate+up (K 2048) and down (K 512); port/iq_repack.h layout.
# moe/engine/q4e.c IQ_TH must match TH here (the kernels are grid-stride: any R / layout works with the engine's grid).
# Per-type layout (in-engine profile, 16 layers, 2026-12-13): IQ3_S v2 R8 (gate+up 234 -> 193 us), IQ2_XS / IQ2_S / IQ3_XXS v2 R4 (-3..5 %),
# IQ4_XS v1 R4 (its kvalues decode is ALU-bound: v2 was slower).  IQCFG="R TH" overrides R / TH for all types.
for c in iq3_s:8: iq4_xs:4:1 iq2_xs:4: iq2_s:4: iq3_xxs:4:; do IFS=: read t r v1 <<< "$c"
  IQ_V1=$v1 python3 -I port/native/gen_iq_moe.py $t port/native/${t}_moe_gemv.comp ${IQCFG:-$r 128}; done
# expert-grouped IQ GEMMs (prefill), R:NT per type (TH 64), fastest on a 1024-token prompt (logs/moe/iqspeed/pf1kt-*): iq3_s R=4 needs no decode registers,
# the decoded types spill at R=4; q4e.c iqg_rpw() must match (R*TH/16 rows per workgroup)
for c in iq3_s:4:4 iq4_xs:2:2 iq2_xs:2:4 iq2_s:2:4 iq3_xxs:2:4; do IFS=: read t r nt <<< "$c"; python3 -I port/native/gen_iq_moe_g.py $t port/native/${t}_moe_g.comp ${IQGCFG:-$r $nt 64}; done
read PF_NL PF_NT PF_TK PF_NH <<< "${PFACFG:-16 2 4 2}"; PF_NH=${PF_NH:-1}   # tiled prefill attention (step 31): lanes per query, tokens per workgroup, keys per tile, heads per thread; the engine reads the same Q4E_PFACFG
sed -i -E "s/^layout\(local_size_x = [0-9]+\) in;/layout(local_size_x = $((PF_NT*8/PF_NH*PF_NL))) in;/; s/^#define NL .*/#define NL ${PF_NL}u/; s/^#define NH .*/#define NH ${PF_NH}u/; s/^#define NT .*/#define NT ${PF_NT}u/; s/^#define TK .*/#define TK ${PF_TK}u/; s|^// q8b_shared .*|// q8b_shared $((PF_TK*64*16*2))|" port/native/qsa_attn_pf.comp
cp port/native/qsa_attn_pf.comp port/native/qsa_attn_pf1.comp   # one-token variant for decode / MTP verify (step 32): same NL, TK, NH, NT = 1
sed -i -E "s/^layout\(local_size_x = [0-9]+\) in;/layout(local_size_x = $((8/PF_NH*PF_NL))) in;/; s/^#define NT .*/#define NT 1u/" port/native/qsa_attn_pf1.comp
for k in qsa_attn_part qsa_attn_pf qsa_attn_pf1 qsa_attn_comb gdn_delta2 hc_gate_mix2 q4k_moe_gemv2 q5k_moe_gemv2 q5k_moe_dn2 moe_pair q8_0p_moe_gemv moe_bucket moe_q4_gu_i8 moe_q5_gu_i8 moe_q4_dn_i8 moe_q5_dn_i8 moe_q6_dn_i8 hc_mix_out router_b gdn_delta_b gdn_pre_b q8_quant q8_0p_gemm_i8 q8_0p_gemm_k1 q4k_moe_gemv q5k_moe_gemv q4k_moe_dn q5k_moe_dn q6k_moe_gemv argmax router_topk hc_norm hc_gate_mix hc_combine gdn_pre gdn_delta gdn_post qsa_prep qsa_gate moe_act moe_combine ple_gate ple_conv qsa_idx_gemm qsa_idx_gemv qsa_idx_gemm_t qsa_idx_prep qsa_idx_pool qsa_idx_score qsa_idx_select q8_0p_gemv_idx lm_select q6_0p_gemm_i8 iq3_s_moe_gemv iq4_xs_moe_gemv iq2_xs_moe_gemv iq2_s_moe_gemv iq3_xxs_moe_gemv iq3_s_moe_g iq4_xs_moe_g iq2_xs_moe_g iq2_s_moe_g iq3_xxs_moe_g; do cp $V/src/attention_decode_gqa.comp $V/src/$k.comp; done
EXTRA="$EXTRA,qsa_attn_part:attention_decode_gqa,qsa_attn_pf:attention_decode_gqa,qsa_attn_pf1:attention_decode_gqa,qsa_attn_comb:attention_decode_gqa,gdn_delta2:attention_decode_gqa,hc_gate_mix2:attention_decode_gqa,q4k_moe_gemv2:attention_decode_gqa,q5k_moe_gemv2:attention_decode_gqa,q5k_moe_dn2:attention_decode_gqa,moe_pair:attention_decode_gqa,q8_0p_moe_gemv:attention_decode_gqa,moe_bucket:attention_decode_gqa,moe_q4_gu_i8:attention_decode_gqa,moe_q5_gu_i8:attention_decode_gqa,moe_q4_dn_i8:attention_decode_gqa,moe_q5_dn_i8:attention_decode_gqa,moe_q6_dn_i8:attention_decode_gqa,hc_mix_out:attention_decode_gqa,router_b:attention_decode_gqa,gdn_delta_b:attention_decode_gqa,gdn_pre_b:attention_decode_gqa,q8_quant:attention_decode_gqa,q8_0p_gemm_i8:attention_decode_gqa,q8_0p_gemm_k1:attention_decode_gqa,attention_decode_gqa_t:attention_decode_gqa,attention_decode_gqa_c:attention_decode_gqa,q8_0p_gemv:q4k_gemv,q8_0p_gemv_s2:q4k_gemv,q8_0p_gemv_tk:q4k_gemv,q8_0p_gemv_v2:q4k_gemv,q4k_moe_gemv:attention_decode_gqa,q5k_moe_gemv:attention_decode_gqa,q4k_moe_dn:attention_decode_gqa,q5k_moe_dn:attention_decode_gqa,q6k_moe_gemv:attention_decode_gqa,argmax:attention_decode_gqa,router_topk:attention_decode_gqa,hc_norm:attention_decode_gqa,hc_gate_mix:attention_decode_gqa,hc_combine:attention_decode_gqa,gdn_pre:attention_decode_gqa,gdn_delta:attention_decode_gqa,gdn_post:attention_decode_gqa,qsa_prep:attention_decode_gqa,qsa_gate:attention_decode_gqa,moe_act:attention_decode_gqa,moe_combine:attention_decode_gqa,ple_gate:attention_decode_gqa,ple_conv:attention_decode_gqa,qsa_idx_gemm:attention_decode_gqa,qsa_idx_gemv:attention_decode_gqa,qsa_idx_gemm_t:attention_decode_gqa,qsa_idx_prep:attention_decode_gqa,qsa_idx_pool:attention_decode_gqa,qsa_idx_score:attention_decode_gqa,qsa_idx_select:attention_decode_gqa,q8_0p_gemv_idx:attention_decode_gqa,lm_select:attention_decode_gqa,q4_0p_gemv:q4k_gemv,q4_0p_gemv_v2:q4k_gemv,q6_0p_gemv:q4k_gemv,q6_0p_gemv_v2:q4k_gemv,q6_0p_gemm_i8:attention_decode_gqa,iq3_s_moe_gemv:attention_decode_gqa,iq4_xs_moe_gemv:attention_decode_gqa,iq2_xs_moe_gemv:attention_decode_gqa,iq2_s_moe_gemv:attention_decode_gqa,iq3_xxs_moe_gemv:attention_decode_gqa,iq3_s_moe_g:attention_decode_gqa,iq4_xs_moe_g:attention_decode_gqa,iq2_xs_moe_g:attention_decode_gqa,iq2_s_moe_g:attention_decode_gqa,iq3_xxs_moe_g:attention_decode_gqa"
# SLIM=1 (default): the KUDA image holds at most 64 kernels; drop the Gemma-era variants the MoE engine (moe/engine/q4e.c) never launches. SLIM=0 keeps everything (then the MoE kernels do not all fit).
if [ "${SLIM:-1}" = 1 ]; then
  for k in add_rmsnorm add_rmsnorm_rows argmax_f32 attention_decode_gqa4_rows attention_decode_gqa_c attention_decode_gqa_rows attention_decode_gqa_sc attention_decode_gqa_t gelu gelu_mul gelu_mul_rows q4k_gemv2 q4k_gemv3 q4k_gemv3x2 q4k_gemv_long q4k_gemvc3 q4k_gemvc3s1 q4k_gemvr8s1 q4k_row q5k_row q6k_gemv q6k_gemv2 q6k_gemv3 q6k_gemvc3 q6k_row rms_add rms_add_scale rms_add_scale_norm rmsnorm rope_neox rope_neox_scaled rope_qk rope_scaled scale_f32 silu silu_mul vec_add vec_mul; do rm -f $V/src/$k.comp; done
  EXTRA=$(echo "$EXTRA" | sed -E 's/,attention_decode_gqa_[tc]:attention_decode_gqa//g')
fi
SLIM_IMAGE=${SLIM:-1} EXTRA_KERNELS="${EXTRA#,}" python3 -I port/convert_shaders.py $V/src build-ewok-gen/ops.json $V/out | tail -1
cp $V/out/ops.vkk $V/ops_vkk.q8b; ls -l $V/ops_vkk.q8b
