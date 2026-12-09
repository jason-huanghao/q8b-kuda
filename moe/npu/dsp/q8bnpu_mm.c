/* q8b-kuda NPU, step N1q: dense matmul on the Hexagon V68 that reads the GPU's q8_0p weights in place (no second copy).
 *   y[m][n] = sum_k x[m][k] * W[n][k]     x, y fp32 (row strides in floats), W q8_0p (port/q8_0_repack.h: rows of k/256 units of
 *   272 bytes = 8 fp16 scales + 8 x 32 int8).
 * Version 2 (pipelined):
 *   - nw HVX worker threads dequantize W unit by unit (32 rows x 256 k) to fp16 rows in VTCM scratch and transpose each 32 x 64 block
 *     in registers (5 vshuff stages) straight into the HMX weight tile layout (vector j of a tile = k pair j of all 32 rows);
 *   - an HMX thread of its own (the V68 port's hmx-queue pattern) runs the fp16 dot products of group g-1 while the workers dequantize
 *     group g and widen the outputs of group g-2 to fp32 (weight and output tiles double-buffered in the HMX VTCM page);
 *   - the next group's weight rows are L2-prefetched one step ahead.
 * VTCM / HMX come from HAP_compute_res in cache mode: acquire() reserves, acquire_cached() grants (held until teardown).
 * Uses the HVX/HMX helpers of the ggml-hexagon V68 port (strongtz/llama.cpp sc8280xp-v68, MIT): hmx-utils.h, hvx-base.h. */
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include "AEEStdErr.h"
#include "HAP_farf.h"
#include "HAP_perf.h"
#include "HAP_compute_res.h"
#include "qurt.h"
#include "hmx-utils.h"
#include "q8bnpu.h"

#define TILE_ELMS 1024
#define NW_MAX 4
#define W_STACK 16384
#define UNIT 272

enum { PH_NOP, PH_ACT, PH_STEP, PH_EXIT };

struct mm_ctx {
    unsigned rctx;
    uint8_t *vtcm; uint32_t vtcm_size, hmx_size;    /* HMX operands live in [vtcm, vtcm + hmx_size) (one page on V68) */
    uint8_t *aux; uint32_t aux_size;                 /* rest of the VTCM: per-worker scratch */
    uint32_t nw;
    volatile int phase;
    /* current job */
    const uint8_t *w; uint32_t k, wrow, n, nku, nkt;
    const float *x; uint32_t xstride, mb, nrt;
    float *y; uint32_t ystride;
    __fp16 *at, *wt[2], *ot[2], *scr[NW_MAX];
    uint32_t G, nct_all, ng, step, dbg;
    uint64_t hmx_us, w0_us;
    qurt_barrier_t b_start, b_done;
    qurt_thread_t tid[NW_MAX + 1];
    int err[NW_MAX];
    int hmx_rc;
};

/* HMX fp16 dot products over tiles, copied from the V68 port's hmx-mm-kernels-tiled.h (MIT); the caller holds the HMX lock */
static void core_dot_chunk_fp16_short(__fp16 *restrict output, const __fp16 *restrict activation,
                                const __fp16 *restrict weight, const __fp16 *restrict scales,
                                uint32_t n_row_tiles, uint32_t n_col_tiles, uint32_t n_dot_tiles) {
    __builtin_assume(n_row_tiles > 0);
    __builtin_assume(n_col_tiles > 0);
    __builtin_assume(n_dot_tiles > 0);
    __builtin_assume(n_dot_tiles <= 32);

    asm volatile(HMX_SET_BIAS("%0") :: "r"((unsigned int)scales));

    const size_t dot_stride = n_dot_tiles * TILE_ELMS;
    const uint32_t range = 2048u * n_dot_tiles - 1;

    for (uint32_t r = 0; r < n_row_tiles; ++r) {
        const __fp16 *row_base = activation + r * dot_stride;
        const __fp16 *col_base = weight;
        __fp16 *out_tile = output + r * n_col_tiles * TILE_ELMS;

        for (size_t c = 0; c < n_col_tiles; ++c) {
            asm volatile(HMX_CLRACC_F16());
            asm volatile(HMX_LOAD_MPY_DEEP_F16("%1", "%2", "%0") : : "r"(range), "r"(row_base), "r"(col_base));
            asm volatile(HMX_STORE_AFTER_F16("%0", "%1") : : "r"(out_tile), "r"(0) : "memory");
            col_base += dot_stride;
            out_tile += TILE_ELMS;
        }
    }
}

static void core_dot_chunk_fp16(__fp16 *restrict output, const __fp16 *restrict activation,
                          const __fp16 *restrict weight, const __fp16 *restrict scales,
                          uint32_t n_row_tiles, uint32_t n_col_tiles, uint32_t n_dot_tiles) {
    if (n_dot_tiles <= 32) {
        core_dot_chunk_fp16_short(output, activation, weight, scales, n_row_tiles, n_col_tiles, n_dot_tiles);
        return;
    }
    __builtin_assume(n_row_tiles > 0);
    __builtin_assume(n_col_tiles > 0);
    __builtin_assume(n_dot_tiles > 32);

    asm volatile(HMX_SET_BIAS("%0") :: "r"((unsigned int)scales));

    const size_t dot_stride = n_dot_tiles * TILE_ELMS;

    for (uint32_t r = 0; r < n_row_tiles; ++r) {
        const __fp16 *row_base = activation + r * dot_stride;
        const __fp16 *col_base = weight;
        __fp16 *out_tile = output + r * n_col_tiles * TILE_ELMS;

        for (size_t c = 0; c < n_col_tiles; ++c) {
            const __fp16 *row_tiles = row_base;
            const __fp16 *col_tiles = col_base;

            asm volatile(HMX_CLRACC_F16());

            const uint32_t n_loops = n_dot_tiles / 32;
            const uint32_t rem = n_dot_tiles % 32;

            for (uint32_t l = 0; l < n_loops; ++l) {
                asm volatile(HMX_LOAD_MPY_DEEP_F16("%1", "%2", "%0") : : "r"(65535), "r"(row_tiles), "r"(col_tiles));
                row_tiles += 32 * TILE_ELMS;
                col_tiles += 32 * TILE_ELMS;
            }

            if (rem > 0) {
                const uint32_t range = 2048u * rem - 1;
                asm volatile(HMX_LOAD_MPY_DEEP_F16("%1", "%2", "%0") : : "r"(range), "r"(row_tiles), "r"(col_tiles));
            }

            asm volatile(HMX_STORE_AFTER_F16("%0", "%1") : : "r"(out_tile), "r"(0) : "memory");

            col_base += dot_stride;
            out_tile += TILE_ELMS;
        }
    }
}

static uint8_t w_stacks[NW_MAX + 1][W_STACK] __attribute__((aligned(128)));

static inline void grp(const struct mm_ctx *c, uint32_t g, uint32_t *ct0, uint32_t *nct, uint32_t *gcols)
{
    *ct0 = g * c->G;
    *nct = c->nct_all - *ct0 < c->G ? c->nct_all - *ct0 : c->G;
    uint32_t c0 = *ct0 * 32;
    *gcols = c->n - c0 < *nct * 32 ? c->n - c0 : *nct * 32;
}

/* L2 prefetch of the 32 weight rows of column tile ct (contiguous) */
static inline void l2_tile(const struct mm_ctx *c, uint32_t ct)
{
    if (ct >= c->nct_all || (c->dbg & 0x10000)) return;   /* debug 0x10000: no prefetch */
    uint32_t h = c->n - ct * 32 < 32 ? c->n - ct * 32 : 32;
    uint64_t ctl = Q6_P_combine_RR(c->wrow, Q6_R_combine_RlRl(c->wrow, h));   /* stride, width, height */
    Q6_l2fetch_AP((void *)(c->w + (size_t)ct * 32 * c->wrow), ctl);
}

/* 32 x 32 32-bit-word transpose a[n][j] -> dst[j][n] (row n at src[n * rs], in VTCM): 5 vshuff stages, stage p pairs rows differing
 * in bit p.  Two passes keep at most 8 vectors live (one pass with all 32 spilled to the DDR stack): pass A runs stages 16 and 8 on
 * the row sets {i, i+8, i+16, i+24} in place, pass B stages 4, 2, 1 on the rows 8j..8j+7 and stores to dst */
#define SHF(x, y) do { HVX_VectorPair w_ = Q6_W_vshuff_VVR(y, x, -4); x = Q6_V_lo_W(w_); y = Q6_V_hi_W(w_); } while (0)
static inline __attribute__((always_inline)) void tr32(HVX_Vector *src, uint32_t rs, HVX_Vector *dst)
{
    for (uint32_t i = 0; i < 8; i++) {
        HVX_Vector a0 = src[i * rs], a1 = src[(i + 8) * rs], a2 = src[(i + 16) * rs], a3 = src[(i + 24) * rs];
        SHF(a0, a2); SHF(a1, a3);
        SHF(a0, a1); SHF(a2, a3);
        src[i * rs] = a0; src[(i + 8) * rs] = a1; src[(i + 16) * rs] = a2; src[(i + 24) * rs] = a3;
    }
    for (uint32_t j = 0; j < 4; j++) {
        HVX_Vector *r = src + 8 * j * rs;
        HVX_Vector b0 = r[0], b1 = r[rs], b2 = r[2 * rs], b3 = r[3 * rs], b4 = r[4 * rs], b5 = r[5 * rs], b6 = r[6 * rs], b7 = r[7 * rs];
        SHF(b0, b4); SHF(b1, b5); SHF(b2, b6); SHF(b3, b7);
        SHF(b0, b2); SHF(b1, b3); SHF(b4, b6); SHF(b5, b7);
        SHF(b0, b1); SHF(b2, b3); SHF(b4, b5); SHF(b6, b7);
        HVX_Vector *d = dst + 8 * j;
        d[0] = b0; d[1] = b1; d[2] = b2; d[3] = b3; d[4] = b4; d[5] = b5; d[6] = b6; d[7] = b7;
    }
}

/* 64 int16 q (|q| <= 128) times per-lane fp16 scales d -> fp16 q*d, rounded once: (0x6600 + q) read as fp16 is exactly 1536 + q;
 * (1536 + q)*d and 1536*d are exact in qf32 (22 significant bits), so is their difference.  (A qf16 subtraction is not exact:
 * qf16 keeps one significant bit less than fp16 and rounds odd q.) */
static inline HVX_Vector dq64(HVX_Vector q, HVX_Vector d, HVX_Vector magic)
{
    HVX_VectorPair pq = Q6_Wqf32_vmpy_VhfVhf(Q6_Vh_vadd_VhVh(q, magic), d);
    HVX_VectorPair pc = Q6_Wqf32_vmpy_VhfVhf(magic, d);
    return Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(Q6_Vqf32_vsub_Vqf32Vqf32(Q6_V_hi_W(pq), Q6_V_hi_W(pc)),
                                                Q6_Vqf32_vsub_Vqf32Vqf32(Q6_V_lo_W(pq), Q6_V_lo_W(pc))));
}

/* ---- weights: unit u (k in [256u, 256u+256)) of rows [r0, r0+32) (rows >= n are zero) -> 8 HMX weight tiles of the column tile
 * (dq64 per 64 weights) */
static void dq_unit(struct mm_ctx *c, uint32_t r0, uint32_t u, HVX_Vector *s, __fp16 *wcol)
{
    const HVX_VectorPred q32 = Q6_Q_vsetq_R(64);     /* first 32 halfwords */
    const HVX_Vector magic = Q6_Vh_vsplat_R(0x6600);
    for (uint32_t r = 0; r < 32 && !(c->dbg & 0x2000); r++) {   /* debug 0x2000: skip the dequant, 0x1000: skip the transpose */
        HVX_Vector *d = s + r * 4;
        if (r0 + r >= c->n) { d[0] = d[1] = d[2] = d[3] = Q6_V_vzero(); continue; }
        const uint8_t *un = c->w + (size_t)(r0 + r) * c->wrow + (size_t)u * UNIT;
        const uint16_t *sc = (const uint16_t *)un;
#pragma unroll
        for (uint32_t h = 0; h < 2; h++) {
            HVX_Vector q = *(const HVX_UVector *)(un + 16 + 128 * h);
            HVX_VectorPair p = Q6_Wh_vunpack_Vb(q);          /* lo: bytes 0..63, hi: bytes 64..127 (sign-extended) */
            HVX_Vector s01 = Q6_V_vmux_QVV(q32, Q6_Vh_vsplat_R(sc[4 * h + 0]), Q6_Vh_vsplat_R(sc[4 * h + 1]));
            HVX_Vector s23 = Q6_V_vmux_QVV(q32, Q6_Vh_vsplat_R(sc[4 * h + 2]), Q6_Vh_vsplat_R(sc[4 * h + 3]));
            d[h * 2 + 0] = dq64(Q6_V_lo_W(p), s01, magic);
            d[h * 2 + 1] = dq64(Q6_V_hi_W(p), s23, magic);
        }
    }
    /* chunk ch (64 k) of the 32 rows -> k tiles 8u + 2ch and 8u + 2ch + 1 (adjacent in memory) */
    if (c->dbg & 0x1000) return;
    if (c->dbg & 0x4000) { hmx_interleave_rows_to_tiles(wcol + (size_t)u * 8 * TILE_ELMS, (const __fp16 *)s, 32, 256, 256, 0, 32); hvx_gather_sync(wcol + (size_t)u * 8 * TILE_ELMS); return; }   /* debug: v1 scatter */
    for (uint32_t ch = 0; ch < 4; ch++) tr32(s + ch, 4, (HVX_Vector *)(wcol + (size_t)(u * 8 + ch * 2) * TILE_ELMS));
}

/* ---- activations: rows [r, r+2) of the m-block (fp32, stride xstride) -> HMX activation tiles at at */
static void act_pair(struct mm_ctx *c, uint32_t r)
{
    const float *row0 = c->x + (size_t)r * c->xstride, *row1 = row0 + c->xstride;
    int v1 = r + 1 < c->mb;
    uint32_t r0 = r / 32, r1 = r % 32;
    for (uint32_t col = 0; col < c->k; col += 32) {
        HVX_Vector a = *(const HVX_UVector *)(row0 + col);
        HVX_Vector b = v1 ? *(const HVX_UVector *)(row1 + col) : Q6_V_vzero();
        HVX_Vector *tile = (HVX_Vector *)(c->at + (size_t)(r0 * c->nkt + col / 32) * TILE_ELMS);
        tile[r1 / 2] = hvx_vec_f32_to_f16_shuff(a, b);
    }
}

/* ---- outputs: rows [r, r+2) of the m-block, columns [ct0*32, ct0*32 + gcols) from the output tiles ot (row tile, col tile) */
static void out_pair(struct mm_ctx *c, uint32_t r, const __fp16 *ot, uint32_t ct0, uint32_t nct, uint32_t gcols)
{
    const HVX_Vector one = hvx_vec_splat_f16(1.0);
    uint32_t r0 = r / 32, r1 = (r % 32) / 2;
    float *y0 = c->y + (size_t)r * c->ystride + ct0 * 32, *y1 = y0 + c->ystride;
    int v1 = r + 1 < c->mb;
    for (uint32_t t = 0; t < nct; t++) {
        const HVX_Vector *tile = (const HVX_Vector *)(ot + (size_t)(r0 * nct + t) * TILE_ELMS);
        HVX_VectorPair vp = Q6_Wqf32_vmpy_VhfVhf(tile[r1], one);
        HVX_Vector o0 = Q6_Vsf_equals_Vqf32(Q6_V_lo_W(vp)), o1 = Q6_Vsf_equals_Vqf32(Q6_V_hi_W(vp));
        uint32_t nv = gcols - t * 32; if (nv > 32) nv = 32;
        if (nv == 32) { *(HVX_UVector *)(y0 + t * 32) = o0; if (v1) *(HVX_UVector *)(y1 + t * 32) = o1; }
        else { float tmp[64] __attribute__((aligned(128))); *(HVX_Vector *)tmp = o0; *(HVX_Vector *)(tmp + 32) = o1;
               memcpy(y0 + t * 32, tmp, nv * 4); if (v1) memcpy(y1 + t * 32, tmp + 32, nv * 4); }
    }
}

static void work(struct mm_ctx *c, uint32_t id)
{
    if (c->phase == PH_ACT) {
        l2_tile(c, id);
        uint32_t np = (c->mb + 1) / 2;
        for (uint32_t p = id; p < np; p += c->nw) act_pair(c, 2 * p);
    } else if (c->phase == PH_STEP) {
        uint32_t s = c->step, ct0, nct, gcols;
        if (s < c->ng) {                                  /* dequantize group s into wt[s & 1]: whole column tiles per worker */
            grp(c, s, &ct0, &nct, &gcols);
            __fp16 *wt = c->wt[s & 1];
            for (uint32_t t = id; t < nct; t += c->nw) {
                l2_tile(c, ct0 + t + c->nw);              /* this worker's next tile (may be in the next group) */
                for (uint32_t u = 0; u < c->nku; u++)
                    dq_unit(c, (ct0 + t) * 32, u, (HVX_Vector *)c->scr[id], wt + (size_t)t * c->nkt * TILE_ELMS);
            }
        }
        if (s >= 2 && s - 2 < c->ng) {                    /* outputs of group s - 2 from ot[s & 1] */
            grp(c, s - 2, &ct0, &nct, &gcols);
            uint32_t np = (c->mb + 1) / 2;
            for (uint32_t p = id; p < np; p += c->nw) out_pair(c, 2 * p, c->ot[s & 1], ct0, nct, gcols);
        }
    }
}

/* the workers get (ctx, id) through a small static table */
static struct { struct mm_ctx *c; uint32_t id; } w_args[NW_MAX];

static void worker_main(void *arg)
{
    struct mm_ctx *c = ((typeof(w_args[0]) *)arg)->c;
    uint32_t id = ((typeof(w_args[0]) *)arg)->id;
    int locked = qurt_hvx_lock(QURT_HVX_MODE_128B) == 0;
    c->err[id] = !locked;
    for (;;) {
        qurt_barrier_wait(&c->b_start);
        if (c->phase == PH_EXIT) break;
        uint64_t t0 = id == 0 ? HAP_perf_get_time_us() : 0;
        if (locked) work(c, id);
        if (id == 0) c->w0_us += HAP_perf_get_time_us() - t0;
        qurt_barrier_wait(&c->b_done);
    }
    if (locked) qurt_hvx_unlock();
    qurt_thread_exit(0);
}

/* HMX thread: holds the HMX lock for its life; in step s it multiplies group s - 1 */
static void hmx_main(void *arg)
{
    struct mm_ctx *c = arg;
    static const __fp16 zscales[128] __attribute__((aligned(256)));
    c->hmx_rc = HAP_compute_res_hmx_lock(c->rctx);
    if (c->hmx_rc) FARF(ERROR, "q8bnpu: hmx_lock -> 0x%x", c->hmx_rc);
    for (;;) {
        qurt_barrier_wait(&c->b_start);
        if (c->phase == PH_EXIT) break;
        uint32_t s = c->step;
        if (c->phase == PH_STEP && !c->hmx_rc && s >= 1 && s - 1 < c->ng) {
            uint64_t t0 = HAP_perf_get_time_us();
            uint32_t ct0, nct, gcols; grp(c, s - 1, &ct0, &nct, &gcols);
            core_dot_chunk_fp16(c->ot[(s - 1) & 1], c->at, c->wt[(s - 1) & 1], zscales, c->nrt, nct, c->nkt);
            c->hmx_us += HAP_perf_get_time_us() - t0;
        }
        qurt_barrier_wait(&c->b_done);
    }
    if (!c->hmx_rc) HAP_compute_res_hmx_unlock(c->rctx);
    qurt_thread_exit(0);
}

static void run_phase(struct mm_ctx *c, int ph)
{
    c->phase = ph;
    qurt_barrier_wait(&c->b_start);
    qurt_barrier_wait(&c->b_done);
}

static int start_thread(struct mm_ctx *c, uint32_t t, void (*fn)(void *), void *arg, const char *name)
{
    qurt_thread_attr_t at;
    qurt_thread_attr_init(&at);
    qurt_thread_attr_set_stack_addr(&at, w_stacks[t]);
    qurt_thread_attr_set_stack_size(&at, W_STACK);
    qurt_thread_attr_set_priority(&at, qurt_thread_get_priority(qurt_thread_get_id()) - 1);
    qurt_thread_attr_set_name(&at, name);
    return qurt_thread_create(&c->tid[t], &at, fn, arg) == QURT_EOK ? 0 : AEE_EFAILED;
}

static int mm_setup(struct mm_ctx *c, uint32_t nw)
{
    unsigned int vtcm_size = 8 * 1024 * 1024, avail, max_page = 0;
    compute_res_vtcm_page_t total, avail_l;
    memset(&total, 0, sizeof total);
    HAP_compute_res_query_VTCM(0, &vtcm_size, &total, &avail, &avail_l);
    for (int i = 0; i < total.page_list_len && i < 8; i++) if (total.page_list[i].page_size > max_page) max_page = total.page_list[i].page_size;
    if (!max_page || max_page > vtcm_size) max_page = vtcm_size;
    compute_res_attr_t attr;
    HAP_compute_res_attr_init(&attr);
    HAP_compute_res_attr_set_serialize(&attr, 0);
    HAP_compute_res_attr_set_cache_mode(&attr, 1);
    HAP_compute_res_attr_set_vtcm_param_v2(&attr, vtcm_size, max_page < vtcm_size ? max_page : vtcm_size, vtcm_size);
    HAP_compute_res_attr_set_hmx_param(&attr, 1);
    c->rctx = HAP_compute_res_acquire(&attr, 1000000);
    if (!c->rctx) { FARF(ERROR, "q8bnpu: VTCM %u acquire failed", vtcm_size); return AEE_ENOMEMORY; }
    void *p; unsigned int sz;
    if (HAP_compute_res_attr_get_vtcm_ptr_v2(&attr, &p, &sz) != 0) { HAP_compute_res_release(c->rctx); c->rctx = 0; return AEE_ENOMEMORY; }
    /* cache mode 1: acquire() only reserves; the VTCM (and HMX) are granted by acquire_cached(), held until teardown */
    int e = HAP_compute_res_acquire_cached(c->rctx, 10000000u);
    if (e) { FARF(ERROR, "q8bnpu: acquire_cached -> 0x%x", e); HAP_compute_res_release(c->rctx); c->rctx = 0; return AEE_ENOMEMORY; }
    c->vtcm = p; c->vtcm_size = sz;
    c->hmx_size = sz > max_page ? max_page : sz;
    c->aux = c->vtcm + c->hmx_size; c->aux_size = sz - c->hmx_size;
    c->nw = nw;
    qurt_barrier_init(&c->b_start, nw + 2);
    qurt_barrier_init(&c->b_done, nw + 2);
    for (uint32_t t = 0; t < nw; t++) {
        w_args[t].c = c; w_args[t].id = t;
        char name[16] = "q8bmm0"; name[5] = (char)('0' + t);
        if (start_thread(c, t, worker_main, &w_args[t], name)) return AEE_EFAILED;   /* not recoverable: barrier count */
    }
    if (start_thread(c, nw, hmx_main, c, "q8bhmx")) return AEE_EFAILED;
    run_phase(c, PH_NOP);   /* the workers have taken their HVX locks and the HMX thread the HMX lock */
    FARF(ALWAYS, "q8bnpu: VTCM %u bytes, HMX page %u, aux %u, %u HVX workers, hmx_lock %d", c->vtcm_size, c->hmx_size, c->aux_size, nw, c->hmx_rc);
    return 0;
}

static struct mm_ctx MM;

void q8bnpu_mm_teardown(void)
{
    struct mm_ctx *c = &MM;
    if (!c->rctx) return;
    c->phase = PH_EXIT;
    qurt_barrier_wait(&c->b_start);
    int st;
    for (uint32_t t = 0; t <= c->nw; t++) qurt_thread_join(c->tid[t], &st);
    qurt_barrier_destroy(&c->b_start); qurt_barrier_destroy(&c->b_done);
    HAP_compute_res_release_cached(c->rctx);
    HAP_compute_res_release(c->rctx);
    memset(c, 0, sizeof *c);
}

AEEResult q8bnpu_mm_q8p(remote_handle64 h, uint32_t w_va, uint32_t n, uint32_t k, uint32_t x_va, uint32_t xstride, uint32_t m,
                        uint32_t y_va, uint32_t ystride, uint32_t nthreads, uint32_t flags,
                        uint64_t *us_tot, uint64_t *us_act, uint64_t *us_dq, uint64_t *us_hmx, uint64_t *us_out)
{
    (void)h;
    struct mm_ctx *c = &MM;
    if (k % 256 || !n || !m || nthreads < 1 || nthreads > NW_MAX) return AEE_EBADPARM;
    if (c->rctx && c->nw != nthreads) q8bnpu_mm_teardown();
    if (!c->rctx) { int e = mm_setup(c, nthreads); if (e) return e; }
    for (uint32_t t = 0; t < c->nw; t++) if (c->err[t]) return AEE_EFAILED;
    if (c->hmx_rc) return AEE_EUNSUPPORTED;
    uint64_t t0 = HAP_perf_get_time_us(), ta = 0, ts = 0;
    c->w = (const uint8_t *)(uintptr_t)w_va; c->k = k; c->wrow = k / 256 * UNIT; c->n = n; c->nku = k / 256; c->nkt = k / 32;
    c->xstride = xstride; c->ystride = ystride; c->dbg = flags; c->hmx_us = c->w0_us = 0;
    /* flags: 1 = invalidate x (written by the CPU/GPU), 4 = invalidate W (once after upload), 2 = flush y */
    /* cache ranges end at the last element used: x / y may be column slices of a larger buffer (x[m][k] at stride xstride), and a range past
     * the mapping fails with AEE_EBADPERMS */
    if (flags & 1) qurt_mem_cache_clean((qurt_addr_t)x_va, ((qurt_size_t)(m - 1) * xstride + k) * 4, QURT_MEM_CACHE_INVALIDATE, QURT_MEM_DCACHE);
    if (flags & 4) qurt_mem_cache_clean((qurt_addr_t)w_va, (qurt_size_t)n * c->wrow, QURT_MEM_CACHE_INVALIDATE, QURT_MEM_DCACHE);
    /* VTCM budget (HMX page): activations mb*k*2 + 2 weight buffers G*32*k*2 + 2 output buffers mb*G*32*2; scratch 16 KB per worker
     * in the aux pages (or the page's tail) */
    uint32_t scr_bytes = 32 * 4 * 128, mb_max = 512;
    int scr_aux = c->aux_size >= c->nw * scr_bytes;
    uint32_t hmx_avail = c->hmx_size - (scr_aux ? 0 : c->nw * scr_bytes);
    while (mb_max > 32 && (size_t)mb_max * k * 2 + 2 * ((size_t)32 * k * 2 + (size_t)mb_max * 32 * 2) > hmx_avail) mb_max /= 2;
    if ((size_t)mb_max * k * 2 >= hmx_avail) return AEE_ENOMEMORY;
    uint32_t G = (hmx_avail - mb_max * k * 2) / (2 * (32 * k * 2 + mb_max * 32 * 2));
    /* weight tiles in the aux page when there is one (HMX reads them there correctly: operands must not straddle a page);
     * debug 0x20000: keep them in the first page */
    int w_aux = !(flags & 0x20000) && scr_aux && c->aux_size - c->nw * scr_bytes >= 2 * 32 * k * 2;
    if (w_aux) {
        uint32_t g1 = (c->aux_size - c->nw * scr_bytes) / (2 * 32 * k * 2), g2 = (hmx_avail - mb_max * k * 2) / (2 * mb_max * 32 * 2);
        G = g1 < g2 ? g1 : g2; if (G > c->nw) G -= G % c->nw;
    }
    if (G > 32) G = 32;
    if (G < 1) return AEE_ENOMEMORY;
    c->G = G; c->nct_all = (n + 31) / 32; c->ng = (c->nct_all + G - 1) / G;
    uint8_t *v = c->vtcm;
    c->at = (__fp16 *)v; v += (size_t)mb_max * k * 2;
    uint8_t *wa = w_aux ? c->aux + c->nw * scr_bytes : NULL;
    for (int b = 0; b < 2; b++) { if (wa) { c->wt[b] = (__fp16 *)wa; wa += (size_t)G * 32 * k * 2; } else { c->wt[b] = (__fp16 *)v; v += (size_t)G * 32 * k * 2; } }
    for (int b = 0; b < 2; b++) { c->ot[b] = (__fp16 *)v; v += (size_t)mb_max * G * 32 * 2; }
    uint8_t *s = scr_aux ? c->aux : v;
    for (uint32_t t = 0; t < c->nw; t++) c->scr[t] = (__fp16 *)(s + (size_t)t * scr_bytes);
    for (uint32_t m0 = 0; m0 < m; m0 += mb_max) {
        c->mb = m - m0 < mb_max ? m - m0 : mb_max;
        c->nrt = (c->mb + 31) / 32;
        c->x = (const float *)(uintptr_t)x_va + (size_t)m0 * xstride;
        c->y = (float *)(uintptr_t)y_va + (size_t)m0 * ystride;
        uint64_t a = HAP_perf_get_time_us();
        /* zero the padding rows of the last row tile (act_pair writes pairs only up to mb) */
        if (c->mb % 32) memset(c->at + (size_t)(c->mb / 32) * c->nkt * TILE_ELMS, 0, (size_t)c->nkt * TILE_ELMS * 2);
        run_phase(c, PH_ACT);
        uint64_t b = HAP_perf_get_time_us(); ta += b - a;
        for (uint32_t st = 0; st < c->ng + 2; st++) { c->step = st; run_phase(c, PH_STEP); }
        ts += HAP_perf_get_time_us() - b;
    }
    if (flags & 2) qurt_mem_cache_clean((qurt_addr_t)y_va, ((qurt_size_t)(m - 1) * ystride + n) * 4, QURT_MEM_CACHE_FLUSH, QURT_MEM_DCACHE);
    if (flags & 0x100) { *us_tot = c->G; *us_act = mb_max; *us_dq = c->ng; *us_hmx = c->hmx_size; *us_out = c->aux_size; return 0; }
    *us_tot = HAP_perf_get_time_us() - t0; *us_act = ta; *us_dq = ts; *us_hmx = c->hmx_us; *us_out = c->w0_us;
    return AEE_SUCCESS;
}
