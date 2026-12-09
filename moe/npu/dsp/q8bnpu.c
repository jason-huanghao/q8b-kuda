/* q8b-kuda NPU library, DSP side (Hexagon V68, CDSP unsigned PD).  See moe/npu/q8bnpu.idl.
 * Step N1: power vote, map / unmap of dma-bufs exported by the Vulkan backend, cache maintenance,
 * HVX read bandwidth with a checksum and an HVX write pattern (coherency in both directions). */
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include "AEEStdErr.h"
#include "HAP_farf.h"
#include "HAP_mem.h"
#include "HAP_perf.h"
#include "HAP_power.h"
#include "qurt.h"
#include "hexagon_types.h"
#include "hexagon_protos.h"
#include "hvx_hexagon_protos.h"
#include "q8bnpu.h"

struct q8bnpu_handle { int powered; };

AEEResult q8bnpu_open(const char *uri, remote_handle64 *h)
{
    (void)uri;
    struct q8bnpu_handle *p = calloc(1, sizeof *p);
    if (!p) return AEE_ENOMEMORY;
    *h = (remote_handle64)p;
    return AEE_SUCCESS;
}

void q8bnpu_mm_teardown(void);

AEEResult q8bnpu_close(remote_handle64 h)
{
    q8bnpu_mm_teardown();
    free((void *)h);
    return AEE_SUCCESS;
}

AEEResult q8bnpu_power(remote_handle64 h, uint32_t burst)
{
    struct q8bnpu_handle *p = (struct q8bnpu_handle *)h;
    HAP_power_request_t r;
    int err;
    memset(&r, 0, sizeof r);
    r.type = HAP_power_set_apptype; r.apptype = HAP_POWER_COMPUTE_CLIENT_CLASS;
    if ((err = HAP_power_set(p, &r)) != 0) return err;
    memset(&r, 0, sizeof r);
    r.type = HAP_power_set_DCVS_v3;
    r.dcvs_v3.set_dcvs_enable = TRUE; r.dcvs_v3.dcvs_enable = burst ? FALSE : TRUE;
    uint32_t lo = burst ? HAP_DCVS_VCORNER_MAX : HAP_DCVS_VCORNER_NOM_PLUS, hi = burst ? HAP_DCVS_VCORNER_MAX : HAP_DCVS_VCORNER_TURBO;
    r.dcvs_v3.set_bus_params = TRUE;  r.dcvs_v3.bus_params.min_corner = lo;  r.dcvs_v3.bus_params.max_corner = hi;  r.dcvs_v3.bus_params.target_corner = hi;
    r.dcvs_v3.set_core_params = TRUE; r.dcvs_v3.core_params.min_corner = lo; r.dcvs_v3.core_params.max_corner = hi; r.dcvs_v3.core_params.target_corner = hi;
    r.dcvs_v3.set_sleep_disable = TRUE; r.dcvs_v3.sleep_disable = TRUE;
    if ((err = HAP_power_set(p, &r)) != 0) return err;
    memset(&r, 0, sizeof r);
    r.type = HAP_power_set_HVX; r.hvx.power_up = TRUE;
    if ((err = HAP_power_set(p, &r)) != 0) return err;
    memset(&r, 0, sizeof r);
    r.type = HAP_power_set_HMX; r.hmx.power_up = TRUE;      /* V68: HMX has its own power rail */
    if ((err = HAP_power_set(p, &r)) != 0) return err;
    HAP_setFARFRuntimeLoggingParams(0xffff, NULL, 0);
    p->powered = 1;
    return AEE_SUCCESS;
}

AEEResult q8bnpu_map(remote_handle64 h, uint32_t fd, uint32_t size, uint32_t *va, uint64_t *us)
{
    (void)h;
    uint64_t t0 = HAP_perf_get_time_us();
    void *p = HAP_mmap(NULL, (int)size, HAP_PROT_READ | HAP_PROT_WRITE, 0, (int)fd, 0);
    *us = HAP_perf_get_time_us() - t0;
    if (p == (void *)-1 || p == NULL) { FARF(ERROR, "q8bnpu: HAP_mmap fd %u size %u failed", fd, size); *va = 0; return AEE_EMMAP; }
    *va = (uint32_t)(uintptr_t)p;
    return AEE_SUCCESS;
}

AEEResult q8bnpu_unmap(remote_handle64 h, uint32_t va, uint32_t size, uint64_t *us)
{
    (void)h;
    uint64_t t0 = HAP_perf_get_time_us();
    int err = HAP_munmap((void *)(uintptr_t)va, (int)size);
    *us = HAP_perf_get_time_us() - t0;
    return err ? AEE_EMMAP : AEE_SUCCESS;
}

/* ---- HVX read: each thread sums its slice as 32 lanes of uint32 (mod 2^32); the lanes of all threads are added the same way. */
struct rd_job { const uint8_t *p; uint32_t n; uint32_t iters; HVX_Vector acc; int err; };

static void rd_thread(void *arg)
{
    struct rd_job *j = arg;
    if (qurt_hvx_lock(QURT_HVX_MODE_128B) != 0) { j->err = 1; qurt_thread_exit(0); }
    HVX_Vector a0 = Q6_V_vzero(), a1 = Q6_V_vzero(), a2 = Q6_V_vzero(), a3 = Q6_V_vzero();
    for (uint32_t it = 0; it < j->iters; it++) {
        const HVX_Vector *v = (const HVX_Vector *)j->p;
        uint32_t nv = j->n / 128, i = 0;
        for (; i + 4 <= nv; i += 4) {
            a0 = Q6_Vw_vadd_VwVw(a0, v[i]); a1 = Q6_Vw_vadd_VwVw(a1, v[i + 1]);
            a2 = Q6_Vw_vadd_VwVw(a2, v[i + 2]); a3 = Q6_Vw_vadd_VwVw(a3, v[i + 3]);
        }
        for (; i < nv; i++) a0 = Q6_Vw_vadd_VwVw(a0, v[i]);
    }
    j->acc = Q6_Vw_vadd_VwVw(Q6_Vw_vadd_VwVw(a0, a1), Q6_Vw_vadd_VwVw(a2, a3));
    qurt_hvx_unlock();
    qurt_thread_exit(0);
}

#define RD_MAX_THREADS 4
#define RD_STACK 16384
static uint8_t rd_stacks[RD_MAX_THREADS][RD_STACK] __attribute__((aligned(128)));

AEEResult q8bnpu_readbw(remote_handle64 h, uint32_t va, uint32_t size, uint32_t nthreads, uint32_t iters, uint64_t *sum, uint64_t *us)
{
    (void)h;
    if (nthreads < 1 || nthreads > RD_MAX_THREADS || (va & 127) || (size % (128u * nthreads))) return AEE_EBADPARM;
    struct rd_job jobs[RD_MAX_THREADS] __attribute__((aligned(128)));
    qurt_thread_t tid[RD_MAX_THREADS];
    uint32_t slice = size / nthreads;
    uint32_t started = 0;
    int status, err = 0;
    uint64_t t0 = HAP_perf_get_time_us();
    for (uint32_t t = 0; t < nthreads; t++) {
        jobs[t].p = (const uint8_t *)(uintptr_t)va + (size_t)t * slice; jobs[t].n = slice; jobs[t].iters = iters; jobs[t].err = 0;
        qurt_thread_attr_t at;
        qurt_thread_attr_init(&at);
        qurt_thread_attr_set_stack_addr(&at, rd_stacks[t]);
        qurt_thread_attr_set_stack_size(&at, RD_STACK);
        qurt_thread_attr_set_priority(&at, qurt_thread_get_priority(qurt_thread_get_id()) - 1);
        char name[16] = "q8brd0"; name[5] = (char)('0' + t);
        qurt_thread_attr_set_name(&at, name);
        if (qurt_thread_create(&tid[t], &at, rd_thread, &jobs[t]) != QURT_EOK) { err = 1; break; }
        started++;
    }
    for (uint32_t t = 0; t < started; t++) { qurt_thread_join(tid[t], &status); err |= jobs[t].err; }
    *us = HAP_perf_get_time_us() - t0;
    if (err) return AEE_EFAILED;
    uint32_t lanes[32] __attribute__((aligned(128)));
    memset(lanes, 0, sizeof lanes);
    for (uint32_t t = 0; t < nthreads; t++) {
        uint32_t l[32] __attribute__((aligned(128)));
        memcpy(l, &jobs[t].acc, 128);
        for (int k = 0; k < 32; k++) lanes[k] += l[k];
    }
    uint64_t s = 0;
    for (int k = 0; k < 32; k++) s += lanes[k];
    *sum = s;
    return AEE_SUCCESS;
}

AEEResult q8bnpu_cache(remote_handle64 h, uint32_t va, uint32_t size, uint32_t op, uint64_t *us)
{
    (void)h;
    qurt_mem_cache_op_t o = op == 1 ? QURT_MEM_CACHE_FLUSH : op == 2 ? QURT_MEM_CACHE_INVALIDATE : QURT_MEM_CACHE_FLUSH_INVALIDATE;
    uint64_t t0 = HAP_perf_get_time_us();
    int err = qurt_mem_cache_clean((qurt_addr_t)va, (qurt_size_t)size, o, QURT_MEM_DCACHE);
    *us = HAP_perf_get_time_us() - t0;
    return err == QURT_EOK ? AEE_SUCCESS : AEE_EFAILED;
}

/* ---- HVX write: word i of the buffer = value + i */
struct wr_job { uint8_t *p; uint32_t n; uint32_t first; uint32_t value; int err; };

static void wr_thread(void *arg)
{
    struct wr_job *j = arg;
    if (qurt_hvx_lock(QURT_HVX_MODE_128B) != 0) { j->err = 1; qurt_thread_exit(0); }
    uint32_t base[32] __attribute__((aligned(128)));
    for (int k = 0; k < 32; k++) base[k] = j->value + j->first + (uint32_t)k;
    HVX_Vector v = *(HVX_Vector *)base, step = Q6_V_vsplat_R(32);
    HVX_Vector *d = (HVX_Vector *)j->p;
    uint32_t nv = j->n / 128;
    for (uint32_t i = 0; i < nv; i++) { d[i] = v; v = Q6_Vw_vadd_VwVw(v, step); }
    qurt_hvx_unlock();
    qurt_thread_exit(0);
}

AEEResult q8bnpu_fill(remote_handle64 h, uint32_t va, uint32_t size, uint32_t nthreads, uint32_t value, uint64_t *us)
{
    (void)h;
    if (nthreads < 1 || nthreads > RD_MAX_THREADS || (va & 127) || (size % (128u * nthreads))) return AEE_EBADPARM;
    struct wr_job jobs[RD_MAX_THREADS];
    qurt_thread_t tid[RD_MAX_THREADS];
    uint32_t slice = size / nthreads, started = 0;
    int status, err = 0;
    uint64_t t0 = HAP_perf_get_time_us();
    for (uint32_t t = 0; t < nthreads; t++) {
        jobs[t].p = (uint8_t *)(uintptr_t)va + (size_t)t * slice; jobs[t].n = slice; jobs[t].first = t * (slice / 4); jobs[t].value = value; jobs[t].err = 0;
        qurt_thread_attr_t at;
        qurt_thread_attr_init(&at);
        qurt_thread_attr_set_stack_addr(&at, rd_stacks[t]);
        qurt_thread_attr_set_stack_size(&at, RD_STACK);
        qurt_thread_attr_set_priority(&at, qurt_thread_get_priority(qurt_thread_get_id()) - 1);
        char name[16] = "q8bwr0"; name[5] = (char)('0' + t);
        qurt_thread_attr_set_name(&at, name);
        if (qurt_thread_create(&tid[t], &at, wr_thread, &jobs[t]) != QURT_EOK) { err = 1; break; }
        started++;
    }
    for (uint32_t t = 0; t < started; t++) { qurt_thread_join(tid[t], &status); err |= jobs[t].err; }
    *us = HAP_perf_get_time_us() - t0;
    return err ? AEE_EFAILED : AEE_SUCCESS;
}
