#!/usr/bin/env python3
"""Expert-indexed GEMV on the "q4x" transcoding of the IQ expert types (port/iq_repack.h): one token, gate+up (K 2048) or down (K 512).
usage: gen_iq_moe.py TYPE OUT.comp [R] [TH] [SUB]     TYPE = iq3_s | iq4_xs | iq2_xs | iq2_s | iq3_xxs

Weights: units of 8 blocks (1168 bytes): d[8] fp16 | m[8][16] signed multipliers per 16 weights | q[8][8][16] 4-bit codes (Q4_0 order),
after a table (IQ4_XS: 256 words byte -> int8 pair; others 16 bytes of zeros).  The codes become the exact int8 grid values with a few
integer ops (see iq_repack.h), then dotPacked4x8 against int8 activations.  IQ4_XS looks its 16 kvalues up from 4 registers by byte select
(env IQ4_REG=1, default: 284 / 205 us gate+up / down in iqmoe_test) instead of the table in shared memory (IQ4_REG=0: 823 / 538 us).
Activations: q8_quant.comp records (per 256: 64 words int8, 8 fp32 scales of the 32-blocks, 16 int sums of the 16-chunks).
Push constants as q4k_moe_gemv: P0 weights, P1 expert ids per slot, P2 x records (uint), P3 y, p4 rows per expert, p5 K, p6 expert stride
(16-byte units), p7 x record stride per slot in words (0 = all slots share x), p8 slots, p9 second-matrix offset (16-byte units; 0 = one matrix).
Lane = SUB consecutive 32-weight sub-blocks of a row (K/32/SUB lanes per row); each thread does R rows of the same slot (x loaded once).
Grid-stride over row groups (the engine launches min(groups, Q4E_IQ_WG)); xor-shuffle reduction over the lanes of a row (subgroups >= 64)."""
import sys, os

T = sys.argv[1]; out = sys.argv[2]; R = int(sys.argv[3]) if len(sys.argv) > 3 else 4; TH = int(sys.argv[4]) if len(sys.argv) > 4 else 128
SUB = int(sys.argv[5]) if len(sys.argv) > 5 else 1
TBW = 256 if T == 'iq4_xs' else 4; TBU = TBW * 4 // 16; UNITU = 1168 // 16
KV = [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113]   # kvalues_iq4nl (ggml-common.h)
KVW = ', '.join(hex(sum((KV[4 * i + k] & 255) << (8 * k) for k in range(4))) + 'u' for i in range(4))
FAC = {'iq3_s': '1.0', 'iq4_xs': '1.0', 'iq2_xs': '0.125', 'iq2_s': '0.125', 'iq3_xxs': '0.25'}[T]

def dec(u):   # 4 codes (bytes) -> 4 int8 values packed
    if T in ('iq2_xs', 'iq2_s'): return f"dec2({u})"
    if T == 'iq3_xxs': return f"dec3({u})"
    return u   # iq3_s: raw codes, corrected below

def subdot():
    L = ["uvec4 q = pc.P0.w[(ub >> 4) + 9u + 8u * b + j];", "uint mm = ld16(ub + 16u + 16u * b + 2u * j);",
         "float d = unpackHalf2x16(ld16(ub + 2u * b)).x;", "int lo = 0, hi = 0;"]
    for k, c in enumerate('xyzw'):
        if T == 'iq4_xs' and os.environ.get('IQ4_REG', '1') == '1':   # kvalues from 4 registers (byte select), no shared memory
            L += [f"lo = sa(xa.{c}, kv4(q.{c} & 0x0F0F0F0Fu), lo); hi = sa(xb.{c}, kv4((q.{c} >> 4) & 0x0F0F0F0Fu), hi);"]
        elif T == 'iq4_xs':
            L += [f"{{ uint t0 = TB[q.{c} & 255u], t1 = TB[(q.{c} >> 8) & 255u], t2 = TB[(q.{c} >> 16) & 255u], t3 = TB[q.{c} >> 24];",
                  f"  lo += sd(xa.{c}, (t0 & 255u) | ((t1 & 255u) << 8) | ((t2 & 255u) << 16) | (t3 << 24)); hi += sd(xb.{c}, (t0 >> 8) | (t1 & 0xff00u) | ((t2 & 0xff00u) << 8) | ((t3 & 0xff00u) << 16)); }}"]
        else:
            L += [f"lo = sa(xa.{c}, {dec(f'(q.{c} & 0x0F0F0F0Fu)')}, lo); hi = sa(xb.{c}, {dec(f'((q.{c} >> 4) & 0x0F0F0F0Fu)')}, hi);"]
    if T == 'iq3_s':
        L += ["lo = 2 * lo - 15 * s0; hi = 2 * hi - 15 * s1;"]
    L += [f"return d * {FAC} * (float(int(mm << 24) >> 24) * float(lo) + float(int(mm << 16) >> 24) * float(hi));"]
    return '\n    '.join(L)

xload = ''.join(f"""        uint sb{t} = rl * {SUB}u + {t}u, xo{t} = slot * uint(pc.p7) + (sb{t} >> 3) * 88u, xj{t} = sb{t} & 7u;
        uvec4 xa{t} = pc.P2.x4[(xo{t} >> 2) + 2u * xj{t}], xb{t} = pc.P2.x4[(xo{t} >> 2) + 2u * xj{t} + 1u];
        float xd{t} = uintBitsToFloat(X.u[xo{t} + 64u + xj{t}]); int xs0{t} = int(X.u[xo{t} + 72u + 2u * xj{t}]), xs1{t} = int(X.u[xo{t} + 73u + 2u * xj{t}]);
""" for t in range(SUB))
rows = ''.join(f"""        {{ uint g0 = (rin0 + {k}u * rpp) * bpr; float a = 0.0;
""" + ''.join(f"""          {{ uint g = g0 + (sb{t} >> 3); a += xd{t} * subdot((ebase + (g >> 3) * {UNITU}u) * 16u, g & 7u, xj{t}, xa{t}, xb{t}, xs0{t}, xs1{t}); }}
""" for t in range(SUB)) + f"""          for (uint m = 1u; m < lpr; m <<= 1) a += subgroupShuffleXor(a, m);
          if (rl == 0u) pc.P3.y[vs * rpe + rin0 + {k}u * rpp] = a; }}
""" for k in range(R))


# v2 (default; env IQ_V1=1 keeps the version above): like q4k_moe_gemv, a group of L = min(32, K/32) lanes owns R consecutive rows of one slot,
# each lane loops over the C = K/32/L sub-blocks lg, lg+L, ... (activations loaded once per sub-block, reused for the R rows), and the R sums are
# reduced with a reduce-scatter butterfly: R-1 shuffles for the first log2(R) steps, then one per step (R=8, L=32: 9 shuffles instead of 40).
V2 = os.environ.get('IQ_V1', '0') != '1'
if V2:
    assert R & (R - 1) == 0 and 2 <= R <= 16 and SUB == 1
    acc = ' '.join(f"float a{k} = 0.0;" for k in range(R))
    rowsum = ''.join(f"""                {{ uint g = (rin + {k}u) * bpr + (sb >> 3); a{k} += xd * subdot((ebase + (g >> 3) * {UNITU}u) * 16u, g & 7u, xj, xa, xb, xs0, xs1); }}
""" for k in range(R))
    red, vals, step, off = [], [f"a{k}" for k in range(R)], 0, []
    while len(vals) > 1:
        h = len(vals) // 2; m = 1 << step; nv = []
        red.append(f"        bit = (lg >> {step}u) & 1u;")
        for i in range(h):
            nm = f"r{step}_{i}"
            red.append(f"        float {nm} = (bit != 0u ? {vals[i + h]} : {vals[i]}) + subgroupShuffleXor(bit != 0u ? {vals[i]} : {vals[i + h]}, {m}u);")
            nv.append(nm)
        off.append(f"((lg >> {step}u) & 1u) * {h}u"); vals = nv; step += 1
    red.append(f"        float t = {vals[0]};")
    red.append(f"        for (uint m = {R}u; m < L; m <<= 1) t += subgroupShuffleXor(t, m);")
    red = '\n'.join(red)
    MAIN2 = f"""void main() {{
    W = KBW(pc.P0); KBW X = KBW(pc.P2);
    uint li = gl_LocalInvocationID.x;
    for (uint i = li; i < {TBW}u; i += {TH}u) TB[i] = W.u[i];
    barrier();
    uint K = uint(pc.p5), nsb = K >> 5, L = min(32u, nsb), C = nsb / L, bpr = K >> 8;
    uint lg = li % L, grp = li / L, ngrp = {TH}u / L;
    uint rpe = uint(pc.p4), nslots = uint(pc.p8), nmat = pc.p9 != 0 ? 2u : 1u, total = nslots * nmat * rpe;
    for (uint rp = gl_WorkGroupID.x * ngrp * {R}u; rp < total; rp += gl_NumWorkGroups.x * ngrp * {R}u) {{   // uniform over the workgroup
        uint rb = rp + grp * {R}u; bool live = rb < total; uint rbc = live ? rb : 0u;
        uint vs = rbc / rpe, mt = vs >= nslots ? 1u : 0u, slot = vs - mt * nslots, rin = rbc - vs * rpe;
        uint ebase = {TBU}u + uint(pc.P1.ids[slot]) * uint(pc.p6) + mt * uint(pc.p9);   // 16-byte units
        {acc}
        if (live) for (uint c = 0u; c < C; c++) {{
            uint sb = lg + L * c, xo = slot * uint(pc.p7) + (sb >> 3) * 88u, xj = sb & 7u;
            uvec4 xa = pc.P2.x4[(xo >> 2) + 2u * xj], xb = pc.P2.x4[(xo >> 2) + 2u * xj + 1u];
            float xd = uintBitsToFloat(X.u[xo + 64u + xj]); int xs0 = int(X.u[xo + 72u + 2u * xj]), xs1 = int(X.u[xo + 73u + 2u * xj]);
{rowsum}        }}
        uint bit;
{red}
        if (live && lg < {R}u) pc.P3.y[rb + {' + '.join(off)}] = t;
    }}
}}
"""

src = f"""#version 450
// GENERATED by gen_iq_moe.py ({T} R={R} TH={TH} SUB={SUB}) - do not edit
#extension GL_EXT_buffer_reference : require
#extension GL_EXT_buffer_reference2 : require
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_shuffle : require
#extension GL_EXT_integer_dot_product : require
layout(buffer_reference, std430, buffer_reference_align = 16) readonly buffer KB0 {{ uvec4 w[]; }};
layout(buffer_reference, std430, buffer_reference_align = 4) readonly buffer KB1 {{ int ids[]; }};
layout(buffer_reference, std430, buffer_reference_align = 16) readonly buffer KB2 {{ uvec4 x4[]; }};
layout(buffer_reference, std430, buffer_reference_align = 4) writeonly buffer KB3 {{ float y[]; }};
layout(buffer_reference, std430, buffer_reference_align = 4) readonly buffer KBW {{ uint u[]; }};
layout(push_constant) uniform PC {{
    KB0 P0;
    KB1 P1;
    KB2 P2;
    KB3 P3;
    int p4;
    int p5;
    int p6;
    int p7;
    int p8;
    int p9;
}} pc;
layout(local_size_x = {TH}) in;
// q8b_shared {TBW * 4}
shared uint TB[{TBW}];
KBW W;
uint ld16(uint a) {{ return (W.u[a >> 2] >> ((a & 2u) << 3)) & 65535u; }}
int sd(uint x, uint w) {{ return dotPacked4x8EXT(int(x), int(w)); }}
int sa(uint x, uint w, int acc) {{ return dotPacked4x8AccSatEXT(int(x), {'w' if T == 'iq3_s' else 'int(w)'}, acc); }}   // accumulate form (iq3_s raw codes unsigned: SU dot), as the other int8 kernels
uint sgn(uint m, uint s) {{ uint k = s * 255u; return (m ^ k) + s; }}   // bytes m > 0; s = 0/1 per byte
const uvec4 KVR = uvec4({KVW});   // kvalues_iq4nl as bytes
uint kvb(uint u) {{ uvec2 h = (u & 8u) != 0u ? KVR.zw : KVR.xy; return (((u & 4u) != 0u ? h.y : h.x) >> ((u & 3u) << 3)) & 255u; }}
uint kv4(uint u) {{ return kvb(u & 15u) | (kvb((u >> 8) & 15u) << 8) | (kvb((u >> 16) & 15u) << 16) | (kvb(u >> 24) << 24); }}
uint dec2(uint u) {{ uint c = u & 0x03030303u; return sgn(c * 17u + 0x08080808u + ((c >> 1) & 0x01010101u), (u >> 3) & 0x01010101u); }}
uint dec3(uint u) {{ uint k = u & 0x07070707u; return sgn((k << 3) + 0x04040404u + ((((k + 0x01010101u) >> 3) & 0x01010101u) << 1), (u >> 3) & 0x01010101u); }}
float subdot(uint ub, uint b, uint j, uvec4 xa, uvec4 xb, int s0, int s1) {{
    {subdot()}
}}
void main() {{
    W = KBW(pc.P0); KBW X = KBW(pc.P2);
    uint li = gl_LocalInvocationID.x;
    for (uint i = li; i < {TBW}u; i += {TH}u) TB[i] = W.u[i];
    barrier();
    uint K = uint(pc.p5), lpr = (K >> 5) / {SUB}u, rpp = {TH}u / lpr;  // lanes per row, rows per pass
    uint rl = li % lpr, rip = li / lpr;
    uint bpr = K >> 8;                                                  // blocks per row
    uint rpe = uint(pc.p4), nslots = uint(pc.p8), nmat = pc.p9 != 0 ? 2u : 1u;
    uint total = nslots * nmat * rpe, rpg = rpp * {R}u;                 // rows, rows per group (one slot: rpe % rpg == 0)
    for (uint r0 = gl_WorkGroupID.x * rpg; r0 < total; r0 += gl_NumWorkGroups.x * rpg) {{
        uint vs = r0 / rpe, mt = vs >= nslots ? 1u : 0u, slot = vs - mt * nslots;
        uint ebase = {TBU}u + uint(pc.P1.ids[slot]) * uint(pc.p6) + mt * uint(pc.p9);   // 16-byte units
{xload}        uint rin0 = r0 - vs * rpe + rip;
{rows}    }}
}}
"""
if V2:
    i = src.index('void main() {'); src = src[:i] + MAIN2
    src = src.replace(f"R={R} TH={TH} SUB={SUB})", f"R={R} TH={TH} SUB={SUB} v2)")
open(out, 'w').write(src)
