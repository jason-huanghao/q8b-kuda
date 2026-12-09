/* q6_0p: 6-bit unit-planar layout for the Turnip GEMV (port/native/gen_q6_0p.py, step C).  A unit = 256 weights = 8 blocks of 32 = 208 bytes:
 *   bytes   0.. 15  8 fp16 scales (block b at 2b)
 *   bytes  16..143  low nibbles: block b at 16 + 16b, uint word w = weights 8w..8w+7, nibble i = low 4 bits of u = q + 32 of weight 8w+i
 *   bytes 144..207  high bits: block b at 144 + 16(b>>1) + 8(b&1), uint word k (0, 1) = high 2 bits of nibble words 2k (bits 4i..4i+1) and 2k+1 (bits 4i+2..)
 * weight = d * q, q in -32..31.  Row stride = K/256 * 208 bytes, K % 256 == 0. */
#ifndef Q6_0P_H
#define Q6_0P_H
#include <stdint.h>
#include <string.h>
/* one block: q[32] in -32..31, scale bits dh -> unit u, block b */
static inline void q6_0p_put_block(uint8_t *unit, int b, uint16_t dh, const int8_t *q)
{
    memcpy(unit + 2 * b, &dh, 2);
    uint32_t lo[4] = {0, 0, 0, 0}, hi[2] = {0, 0};
    for (int j = 0; j < 32; j++) {
        uint32_t u = (uint32_t)(q[j] + 32); int w = j / 8, i = j % 8;
        lo[w] |= (u & 15u) << (4 * i);
        hi[w >> 1] |= (u >> 4) << (4 * i + 2 * (w & 1));
    }
    memcpy(unit + 16 + 16 * b, lo, 16);
    memcpy(unit + 144 + 16 * (b >> 1) + 8 * (b & 1), hi, 8);
}
#endif
