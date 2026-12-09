/* q8b-kuda NPU host library: see npu.h. */
#include "npu.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include "remote.h"

static remote_handle64 H = (remote_handle64)-1;

static double now_ms(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec * 1e3 + t.tv_nsec / 1e6; }

remote_handle64 npu_handle(void) { return H; }

int npu_open(int burst)
{
    if (H != (remote_handle64)-1) return 0;
    struct remote_rpc_control_unsigned_module u = { .domain = CDSP_DOMAIN_ID, .enable = 1 };
    int err = remote_session_control(DSPRPC_CONTROL_UNSIGNED_MODULE, &u, sizeof u);
    if (err) { fprintf(stderr, "npu: unsigned PD not enabled: 0x%x\n", err); return err; }
    err = q8bnpu_open("file:///libq8bnpu_skel.so?q8bnpu_skel_handle_invoke&_modver=1.0&_dom=cdsp", &H);
    if (err) { fprintf(stderr, "npu: open failed: 0x%x (ADSP_LIBRARY_PATH must hold libq8bnpu_skel.so)\n", err); H = (remote_handle64)-1; return err; }
    struct remote_rpc_control_latency l = { .enable = 1 };
    if ((err = remote_handle64_control(H, DSPRPC_CONTROL_LATENCY, &l, sizeof l))) fprintf(stderr, "npu: latency mode not set: 0x%x\n", err);
    if ((err = q8bnpu_power(H, burst ? 1 : 0))) { fprintf(stderr, "npu: power vote failed: 0x%x\n", err); npu_close(); return err; }
    return 0;
}

void npu_close(void)
{
    if (H != (remote_handle64)-1) q8bnpu_close(H);
    H = (remote_handle64)-1;
}

int npu_map(int fd, void *host, size_t size, uint32_t *va, double *host_ms, double *dsp_ms)
{
    double t0 = now_ms();
    int err = fastrpc_mmap(CDSP_DOMAIN_ID, fd, host, 0, size, FASTRPC_MAP_FD_DELAYED);
    double t1 = now_ms();
    if (err) { fprintf(stderr, "npu: fastrpc_mmap fd %d size %zu failed: 0x%x\n", fd, size, err); return err; }
    uint64 us = 0;
    err = q8bnpu_map(H, (uint32_t)fd, (uint32_t)size, va, &us);
    if (host_ms) *host_ms = t1 - t0;
    if (dsp_ms) *dsp_ms = us / 1e3;
    if (err) { fprintf(stderr, "npu: DSP map fd %d size %zu failed: 0x%x\n", fd, size, err); fastrpc_munmap(CDSP_DOMAIN_ID, fd, host, size); }
    return err;
}

int npu_unmap(int fd, void *host, size_t size, uint32_t va, double *ms)
{
    double t0 = now_ms();
    uint64 us = 0;
    int e1 = q8bnpu_unmap(H, va, (uint32_t)size, &us);
    int e2 = fastrpc_munmap(CDSP_DOMAIN_ID, fd, host, size);
    if (ms) *ms = now_ms() - t0;
    if (e1 || e2) fprintf(stderr, "npu: unmap fd %d: DSP 0x%x host 0x%x\n", fd, e1, e2);
    return e1 ? e1 : e2;
}

uint64 npu_ref_sum(const void *p, size_t n, uint32_t iters)
{
    uint32_t lanes[32] = {0};
    const uint32_t *w = p;
    for (size_t i = 0; i < n / 4; i++) lanes[i & 31] += w[i];
    uint64 s = 0;
    for (int k = 0; k < 32; k++) s += (uint32_t)(lanes[k] * iters);
    return s;
}
