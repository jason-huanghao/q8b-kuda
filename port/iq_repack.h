/* IQ expert tensors (IQ3_S, IQ2_XS, IQ2_S, IQ3_XXS, IQ4_XS) -> "q4x" for the Turnip expert GEMVs (port/native/gen_iq_moe.py).
 * The IQ grids make the GPU look values up per 4..8 weights; shared-memory lookups cost 2-3x the whole kernel time on the Adreno 690.
 * But every grid coordinate takes only a few values, so at load time each weight is rewritten as a 4-bit code that the kernel turns into the
 * exact same integer with a few bit operations (no table):
 *   IQ3_S   : grid bytes 1,3,..,15 with sign  -> u = (v + 15) / 2,  v = 2u - 15
 *   IQ2_XS/S: grid bytes 8,25,43 with sign    -> u = c | sign << 3 (c = 0,1,2),  |v| = 8 + 17c + (c >> 1)
 *   IQ3_XXS : grid bytes 4,12,..,52,62, sign  -> u = k | sign << 3 (k = 0..7),   |v| = 4 + 8k + 2 (k == 7)
 *   IQ4_XS  : u = the original index; value = kvalues_iq4nl[u] (looked up in a 256-entry byte-pair table in shared memory)
 * Scales stay exact: per 16 weights a signed byte multiplier m and per block the original fp16 d; weight = d * F * m * v with a per-type
 * constant F (IQ3_S: m = 1 + 2 sc, F 1; IQ2: m = 2 s + 1, F 1/8; IQ3_XXS: m = 2 s + 1, F 1/4; IQ4_XS: m = ls - 32, F 1).
 * Unit of 8 blocks (1168 bytes = 73 x 16): d[8] fp16 | m[8][16] | q[8][8 sub-blocks][16 bytes]; byte i of sub-block j holds weight 32j+i in its low
 * nibble and weight 32j+16+i in its high nibble (Q4_0 order).  4.56 bits per weight on the GPU (the IQ files: 2.31..4.25); host RAM is not kept.
 * Tables come from ggml-common.h (MIT, llama.cpp). */
#ifndef IQ_REPACK_H
#define IQ_REPACK_H
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifndef GGML_COMMON_DECL_C
#define GGML_COMMON_DECL_C
#define GGML_COMMON_IMPL_C
#include "ggml-common.h"
#endif
enum { IQT_IQ2_XS = 17, IQT_IQ3_XXS = 18, IQT_IQ3_S = 21, IQT_IQ2_S = 22, IQT_IQ4_XS = 23 };
#define IQX_UNIT 1168   /* bytes per 8 blocks on the GPU */
static inline int iq_is(int type) { return type == IQT_IQ2_XS || type == IQT_IQ3_XXS || type == IQT_IQ3_S || type == IQT_IQ2_S || type == IQT_IQ4_XS; }
static inline int iq_bs(int type) { switch (type) { case IQT_IQ2_XS: return 74; case IQT_IQ3_XXS: return 98; case IQT_IQ3_S: return 110; case IQT_IQ2_S: return 82; case IQT_IQ4_XS: return 136; } return 0; }
/* lookup table in front of the weights: only IQ4_XS needs one (256 words), the others get 16 bytes of zeros so the layout is uniform */
static inline size_t iq_tbl_bytes(int type) { return type == IQT_IQ4_XS ? 1024 : 16; }
static inline void iq_table(int type, uint8_t *dst)
{
    if (type == IQT_IQ4_XS) { uint32_t v[256]; for (int i = 0; i < 256; i++) v[i] = (uint8_t)kvalues_iq4nl[i & 15] | (uint32_t)(uint8_t)kvalues_iq4nl[i >> 4] << 8; memcpy(dst, v, sizeof v); }
    else memset(dst, 0, 16);
}
/* GPU bytes of a tensor of n GGML bytes */
static inline size_t iq_dev_bytes(int type, size_t n) { return n / ((size_t)8 * iq_bs(type)) * IQX_UNIT; }
static inline void iq_bad(const char *what, int v) { fprintf(stderr, "iq_repack: unexpected %s value %d (grid table changed?)\n", what, v); exit(2); }
static inline int iq_code_3s(int g, int neg) { if (g < 1 || g > 15 || !(g & 1)) iq_bad("iq3_s grid", g); int v = neg ? -g : g; return (v + 15) / 2; }
static inline int iq_code_2(int g, int neg) { int c = g == 8 ? 0 : g == 25 ? 1 : g == 43 ? 2 : -1; if (c < 0) iq_bad("iq2 grid", g); return c | neg << 3; }
static inline int iq_code_3xxs(int g, int neg) { int k = g == 62 ? 7 : (g - 4) / 8; if (g != 62 && (g < 4 || g > 52 || (g - 4) % 8)) iq_bad("iq3_xxs grid", g); return k | neg << 3; }
/* one GGML block -> d, 16 multipliers, 256 codes */
static inline void iq_block(int type, const uint8_t *x, uint16_t *d, int8_t m[16], uint8_t u[256])
{
    memcpy(d, x, 2);
    if (type == IQT_IQ3_S) {
        const uint8_t *qs = x + 2, *qh = x + 66, *sg = x + 74, *sc = x + 106;
        for (int ib = 0; ib < 8; ib++) {
            int s = (sc[ib / 2] >> 4 * (ib & 1)) & 15; m[2 * ib] = m[2 * ib + 1] = (int8_t)(1 + 2 * s);
            for (int l = 0; l < 4; l++) {
                const uint8_t *g1 = (const uint8_t *)(iq3s_grid + (qs[8 * ib + 2 * l] | ((qh[ib] << (8 - 2 * l)) & 256)));
                const uint8_t *g2 = (const uint8_t *)(iq3s_grid + (qs[8 * ib + 2 * l + 1] | ((qh[ib] << (7 - 2 * l)) & 256)));
                uint8_t s8 = sg[4 * ib + l];
                for (int j = 0; j < 4; j++) { u[32 * ib + 8 * l + j] = (uint8_t)iq_code_3s(g1[j], (s8 >> j) & 1); u[32 * ib + 8 * l + 4 + j] = (uint8_t)iq_code_3s(g2[j], (s8 >> (j + 4)) & 1); }
            }
        }
    } else if (type == IQT_IQ2_XS || type == IQT_IQ2_S) {
        const uint8_t *sc = x + (type == IQT_IQ2_XS ? 66 : 74);
        for (int ib = 0; ib < 8; ib++) {
            m[2 * ib] = (int8_t)(2 * (sc[ib] & 15) + 1); m[2 * ib + 1] = (int8_t)(2 * (sc[ib] >> 4) + 1);
            for (int l = 0; l < 4; l++) {
                const uint8_t *g; uint8_t s8;
                if (type == IQT_IQ2_XS) { uint16_t q; memcpy(&q, x + 2 + 2 * (4 * ib + l), 2); g = (const uint8_t *)(iq2xs_grid + (q & 511)); s8 = ksigns_iq2xs[q >> 9]; }
                else { const uint8_t *qs = x + 2, *qh = x + 66; g = (const uint8_t *)(iq2s_grid + (qs[4 * ib + l] | ((qh[ib] << (8 - 2 * l)) & 0x300))); s8 = qs[32 + 4 * ib + l]; }
                for (int j = 0; j < 8; j++) u[32 * ib + 8 * l + j] = (uint8_t)iq_code_2(g[j], (s8 >> j) & 1);
            }
        }
    } else if (type == IQT_IQ3_XXS) {
        const uint8_t *qs = x + 2, *ss = x + 66;
        for (int ib = 0; ib < 8; ib++) {
            uint32_t aux; memcpy(&aux, ss + 4 * ib, 4); m[2 * ib] = m[2 * ib + 1] = (int8_t)(2 * (aux >> 28) + 1);
            for (int l = 0; l < 4; l++) {
                uint8_t s8 = ksigns_iq2xs[(aux >> 7 * l) & 127];
                const uint8_t *g1 = (const uint8_t *)(iq3xxs_grid + qs[8 * ib + 2 * l]), *g2 = (const uint8_t *)(iq3xxs_grid + qs[8 * ib + 2 * l + 1]);
                for (int j = 0; j < 4; j++) { u[32 * ib + 8 * l + j] = (uint8_t)iq_code_3xxs(g1[j], (s8 >> j) & 1); u[32 * ib + 8 * l + 4 + j] = (uint8_t)iq_code_3xxs(g2[j], (s8 >> (j + 4)) & 1); }
            }
        }
    } else if (type == IQT_IQ4_XS) {
        uint16_t sh; memcpy(&sh, x + 2, 2); const uint8_t *sl = x + 4, *qs = x + 8;
        for (int ib = 0; ib < 8; ib++) {
            int ls = ((sl[ib / 2] >> 4 * (ib % 2)) & 15) | (((sh >> 2 * ib) & 3) << 4); m[2 * ib] = m[2 * ib + 1] = (int8_t)(ls - 32);
            for (int j = 0; j < 16; j++) { u[32 * ib + j] = qs[16 * ib + j] & 15; u[32 * ib + 16 + j] = qs[16 * ib + j] >> 4; }
        }
    }
}
/* nunits units of 8 GGML blocks -> nunits * IQX_UNIT bytes */
static inline void iq_repack_units(int type, uint8_t *dst, const uint8_t *src, size_t nunits)
{
    const int bs = iq_bs(type);
    for (size_t un = 0; un < nunits; un++, src += (size_t)8 * bs, dst += IQX_UNIT) {
        for (int b = 0; b < 8; b++) {
            uint16_t d; int8_t m[16]; uint8_t u[256]; iq_block(type, src + (size_t)b * bs, &d, m, u);
            memcpy(dst + 2 * b, &d, 2); memcpy(dst + 16 + 16 * b, m, 16);
            uint8_t *q = dst + 144 + 128 * b;
            for (int j = 0; j < 8; j++) for (int i = 0; i < 16; i++) q[16 * j + i] = (uint8_t)(u[32 * j + i] | u[32 * j + 16 + i] << 4);
        }
    }
}
#endif
