#!/usr/bin/env python3
"""P1+P2 (P2: tok_is_spm(E.tok) with E.tok==NULL for tokenizer-less synthetic models):
P1: libs/engine/src/llm.c weights_upload()/ref list dereference &w_X[l] for arrays that weights_bind() (non-Gemma path)
never allocates (w_inp_gate, w_proj, w_ple_post_norm, w_layer_scale are only calloc'd in weights_bind4()).
On EwokOS the NULL page may be readable; on Linux it SEGVs. Patch: guard NULL base arrays. Output = patched COPY; reference tree untouched."""
import re, sys
src, dst = sys.argv[1:3]
t = open(src).read()
n = 0
def guard(m):
    global n; n += 1
    return f'({m.group(1)} ? &{m.group(1)}[l] : NULL)'
t = re.sub(r'(weight \*arr\[\] = \{)(.*?)(\};)',
           lambda m: m.group(1) + re.sub(r'&(w_\w+)\[l\]', guard, m.group(2)) + m.group(3), t, flags=re.S)
t, k = re.subn(r'if \(arr\[k\]->ti == ti', 'if (arr[k] && arr[k]->ti == ti', t)
t, k2 = re.subn(r'first_piece && tok_is_spm\(E\.tok\)', 'first_piece && E.tok && tok_is_spm(E.tok)', t)
# P4 (optimization, not a bug fix): prefill the prompt 3 tokens per weight read via stepT (the speculative path's kernels),
# instead of one token per step.  LLM_PREFILL_T=1 restores the original behaviour; the last token always runs alone (logits).
old4 = """        for (int i = 0; i < n_ids; i++)
            step(ids[i], pos++, i + 1 < n_ids ? NULL : logits);
    }
    st->prefill_ms = now_ms() - t0;"""
new4 = """        const char *pte = getenv("LLM_PREFILL_T");
        int pt = pte ? atoi(pte) : 3;
        if (pt > 3 || pt < 1 || (pt == 3 && !(f_q4k_gemvc3 && f_q6k_gemvc3)) ||
            (pt == 2 && !(f_q4k_gemv2 && f_q6k_gemv2)))
            pt = 1;
        int i = 0;
        while (pt >= 2 && i + pt < n_ids) {
            int o3[3];
            stepT(ids + i, pt, i, o3, NULL);
            i += pt;
        }
        for (; i < n_ids; i++)
            step(ids[i], i, i + 1 < n_ids ? NULL : logits);
        pos = n_ids;
    }
    st->prefill_ms = now_ms() - t0;"""
assert t.count(old4) == 1
new4 = new4.replace("stepT(ids + i, pt, i, o3, NULL);", "prefill_skip_head = 1; stepT(ids + i, pt, i, o3, NULL); prefill_skip_head = 0;")
t = t.replace(old4, new4)
# P4b: during prefill the T-column lm_head + argmax is dead work: stepT returns before it when prefill_skip_head is set
i0 = t.index("static void stepT(const int *toks, int T, int pos0, int *out, float *logitsN)")
i1 = t.index("    const weight *head = w_output.ti ? &w_output : &w_emb;", i0)
t = t[:i1] + "    if (prefill_skip_head)\n        return;\n" + t[i1:]
t = t[:i0] + "static int prefill_skip_head;\n" + t[i0:]
# P5 (optimization): optional "q4k_gemv_long" kernel (deeper K-split, 256 threads) for Q4_K rows with K > 8192 (the Qwen3-4B ffn_down)
t = t.replace("f_q4k_gemv, f_q6k_gemv, f_q4k_row, f_q6k_row,", "f_q4k_gemv, f_q6k_gemv, f_q4k_row, f_q6k_row, f_q4k_gemv_long,", 1)
old5 = "(K <= 2560 && nr >= 4096 && f_q4k_r8s1 ?\n                       f_q4k_r8s1 : f_q4k_gemv)) :"
assert t.count(old5) == 1
t = t.replace(old5, "(K <= 2560 && nr >= 4096 && f_q4k_r8s1 ?\n                       f_q4k_r8s1 : (K > 8192 && f_q4k_gemv_long ? f_q4k_gemv_long : f_q4k_gemv))) :")
old6 = "    for (unsigned i = 0; i < sizeof(opt) / sizeof(opt[0]); i++)"
assert t.count(old6) == 1
t = t.replace(old6, "    {   /* optional Turnip kernel */\n        if (kuModuleGetFunction(&f_q4k_gemv_long, mod, \"q4k_gemv_long\") != KUDA_SUCCESS) f_q4k_gemv_long = NULL;\n    }\n" + old6)
# P6 (optimization): optional "attention_decode_gqa_t" (Turnip-native, one workgroup per KV head, online softmax) for G==4, hd==128
t = t.replace("f_q6k_row, f_q4k_gemv_long,", "f_q6k_row, f_q4k_gemv_long, f_gqa_t, f_gqa_c,", 1)
t = t.replace("static CUdeviceptr dK, dV;", "static CUdeviceptr gqa_scr;\nstatic CUdeviceptr dK, dV;", 1)
old7 = "        if (f_gqa3 && (G == 1 || G == 2 || G == 4) && hd <= 128 &&"
assert t.count(old7) == 1
new7 = ("        if (f_gqa_t && f_gqa_c && G == 4 && hd == 128 && kv <= 8) {\n"
        "            /* split-K flash decoding: 8 splits per KV head -> scratch, then merge */\n"
        "            if (!gqa_scr) CHECK(kuMemAlloc(&gqa_scr, (size_t)8 * 8 * 130 * 16));\n"
        "            void *p1[10] = { &q, &Kc, &Vc, &gqa_scr, &heads, &kv, &hd, &plen, &ctx_max, &scale };\n"
        "            launch1d(f_gqa_t, kv * 8 * 256, 256, p1);\n"
        "            void *p2[10] = { &gqa_scr, &Kc, &Vc, &out, &heads, &kv, &hd, &plen, &ctx_max, &scale };\n"
        "            launch1d(f_gqa_c, kv * 128, 128, p2);\n"
        "        } else\n")
t = t.replace(old7, new7 + old7)
old8 = "    {   /* optional Turnip kernel */\n"
assert t.count(old8) == 1
t = t.replace(old8, old8 + "        if (kuModuleGetFunction(&f_gqa_t, mod, \"attention_decode_gqa_t\") != KUDA_SUCCESS) f_gqa_t = NULL;\n"
        "        if (kuModuleGetFunction(&f_gqa_c, mod, \"attention_decode_gqa_c\") != KUDA_SUCCESS) f_gqa_c = NULL;\n")
open(dst, 'w').write(t)
print(f'guarded {n} array refs, {k} loop tests, {k2} tok_is_spm(NULL) sites')
