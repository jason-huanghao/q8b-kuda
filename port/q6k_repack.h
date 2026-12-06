/* Q6_K -> "unit-planar" layout for the expert-indexed Turnip GEMV (q6k_moe_gemv).  A GGML Q6_K block is 210 bytes: ql[128], qh[64], int8 scales[16], fp16 d.
 * Group 8 consecutive blocks (1680 bytes = 105 x 16) into a unit, in order: d[8] (16 B) | scales[8][16] (128 B) | ql[8][128] (1024 B) | qh[8][64] (512 B).
 * ql is additionally permuted per block so that lane ch (0..7; half = ch>>2, sub = ch&3) finds its 16 bytes contiguous: chunk ch = ql[64*half + 8*sub .. +8] ++ ql[64*half + 32 + 8*sub .. +8].
 * qh keeps its order (lane ch uses qh[8*ch .. +8]).  Same total size; the block count of a tensor must be a multiple of 8 (always true for Qwen4 experts).  src/dst may not overlap. */
#ifndef Q6K_REPACK_H
#define Q6K_REPACK_H
#include <stddef.h>
#include <stdint.h>
#include <string.h>
static inline void q6k_repack_units(uint8_t *dst, const uint8_t *src, size_t nunits)
{
    for (size_t u = 0; u < nunits; u++, src += 1680, dst += 1680)
        for (int b = 0; b < 8; b++) {
            const uint8_t *s = src + 210 * b;                 /* ql 0..127, qh 128..191, scales 192..207, d 208..209 */
            memcpy(dst + 2 * b, s + 208, 2);
            memcpy(dst + 16 + 16 * b, s + 192, 16);
            uint8_t *ql = dst + 144 + 128 * b;
            for (int ch = 0; ch < 8; ch++) {
                int half = ch >> 2, sub = ch & 3;
                memcpy(ql + 16 * ch, s + 64 * half + 8 * sub, 8);
                memcpy(ql + 16 * ch + 8, s + 64 * half + 32 + 8 * sub, 8);
            }
            memcpy(dst + 144 + 1024 + 64 * b, s + 128, 64);
        }
}
#endif
