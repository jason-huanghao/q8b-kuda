/* Q8_0 -> "unit-planar" layout for the Turnip GEMV (q8_0p_gemv).  A GGML Q8_0 row is K/32 blocks of 34 bytes (fp16 d, 32 x int8).
 * Group 8 blocks (256 weights, 272 bytes) into a unit and permute it: bytes 0..15 = the 8 fp16 scales, bytes 16..271 = the 8 x 32 int8 quants.
 * Same size, same row stride; every 16-byte load is aligned and contiguous.  K % 256 == 0, dst/src may not overlap. */
#ifndef Q8_0_REPACK_H
#define Q8_0_REPACK_H
#include <stddef.h>
#include <stdint.h>
#include <string.h>
static inline void q8_0_repack_units(uint8_t *dst, const uint8_t *src, size_t nunits)
{
    for (size_t u = 0; u < nunits; u++, src += 272, dst += 272)
        for (int b = 0; b < 8; b++) {
            memcpy(dst + 2 * b, src + 34 * b, 2);
            memcpy(dst + 16 + 32 * b, src + 34 * b + 2, 32);
        }
}
#endif
