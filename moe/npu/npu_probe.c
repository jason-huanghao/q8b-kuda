/* Step N1 probe (moe/PLAN.md): GPU memory from the KUDA Vulkan backend, exported as dma-bufs, mapped into the
 * Hexagon DSP.  Measures map / unmap cost, DSP HVX read bandwidth with a checksum, DSP cache maintenance cost,
 * and coherency in both directions (CPU/GPU writes -> DSP reads, DSP writes -> CPU/GPU reads).
 * usage: npu_probe [MB ...]   (default 16 128 448)
 *        npu_probe maptotal MB                        map MB-MiB pieces until one fails (how much the DSP maps at once)
 *        npu_probe mm MODEL.gguf TENSOR M [THREADS]   step N1q: y = x . W^T on the NPU from a real Q8_0 tensor repacked to q8_0p,
 *                                                       error vs fp64 next to the GPU path's int8-activation error (emulated)
 * run:   ADSP_LIBRARY_PATH=<dir of libq8bnpu_skel.so> build-llm-vk/npu_probe */
#include <kuda.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <fcntl.h>
#include <math.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include "npu.h"
#include "q8_0_repack.h"

int q8b_vk_export(CUdeviceptr p, int *fd, void **host, size_t *off, size_t *size);

#define CK(x) do { int e_ = (int)(x); if (e_) { fprintf(stderr, "FAIL %s:%d %s -> %d (0x%x)\n", __FILE__, __LINE__, #x, e_, e_); exit(1); } } while (0)

static double now_ms(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec * 1e3 + t.tv_nsec / 1e6; }

static void fill_rand(uint32_t *w, size_t n, uint32_t seed)
{
    uint32_t x = seed * 2654435761u + 1;
    for (size_t i = 0; i < n; i++) { x ^= x << 13; x ^= x >> 17; x ^= x << 5; w[i] = x; }
}

static int test_one(size_t mb)
{
    size_t n = mb << 20;
    remote_handle64 h = npu_handle();
    CUdeviceptr d;
    CK(kuMemAlloc(&d, n));
    uint32_t *buf = malloc(n);
    fill_rand(buf, n / 4, (uint32_t)mb);
    CK(kuMemcpyHtoD(d, buf, n));
    CK(kuCtxSynchronize());
    int fd; void *host; size_t off, asz;
    if (q8b_vk_export(d, &fd, &host, &off, &asz)) { fprintf(stderr, "export failed (Q4E_DMABUF=1?)\n"); return 1; }
    printf("== %zu MiB: fd %d alloc %zu off %zu host %p\n", mb, fd, asz, off, host);
    uint32_t va; double hm, dm;
    double t0 = now_ms();
    CK(npu_map(fd, host, asz, &va, &hm, &dm));
    printf("map: host fastrpc_mmap %.2f ms, DSP HAP_mmap %.2f ms, total %.2f ms (%.2f ms/GiB) va 0x%08x\n",
           hm, dm, now_ms() - t0, (now_ms() - t0) / (asz / 1073741824.0), va);
    va += (uint32_t)off;
    uint64 sum, us, ref = npu_ref_sum(buf, n, 1);
    int bad = 0;
    /* first touch: invalidate (cost), then checksum */
    CK(q8bnpu_cache(h, va, (uint32_t)n, 2, &us));
    printf("cache invalidate: %.3f ms (%.2f ms/GiB)\n", us / 1e3, us / 1e3 / (n / 1073741824.0));
    for (uint32_t nt = 1; nt <= 4; nt *= 2) {
        CK(q8bnpu_readbw(h, va, (uint32_t)n, nt, 1, &sum, &us));
        int ok = sum == ref; bad |= !ok;
        printf("readbw %u thr x1: %.2f GB/s sum %s\n", nt, n / (us * 1e3), ok ? "ok" : "MISMATCH");
    }
    for (uint32_t nt = 1; nt <= 4; nt *= 2) {
        CK(q8bnpu_readbw(h, va, (uint32_t)n, nt, 3, &sum, &us));
        int ok = sum == npu_ref_sum(buf, n, 3); bad |= !ok;
        printf("readbw %u thr x3: %.2f GB/s sum %s\n", nt, 3.0 * n / (us * 1e3), ok ? "ok" : "MISMATCH");
    }
    /* CPU/GPU write after the DSP has cached the data: without and with invalidate */
    fill_rand(buf, n / 4, (uint32_t)mb + 1000);
    CK(kuMemcpyHtoD(d, buf, n));
    CK(kuCtxSynchronize());
    ref = npu_ref_sum(buf, n, 1);
    CK(q8bnpu_readbw(h, va, (uint32_t)n, 4, 1, &sum, &us));
    printf("after host rewrite, no invalidate: sum %s\n", sum == ref ? "ok (coherent or not cached)" : "stale");
    CK(q8bnpu_cache(h, va, (uint32_t)n, 2, &us));
    CK(q8bnpu_readbw(h, va, (uint32_t)n, 4, 1, &sum, &us));
    printf("after host rewrite + invalidate: sum %s\n", sum == ref ? "ok" : "MISMATCH");
    bad |= sum != ref;
    /* DSP writes -> host / GPU reads */
    uint32_t value = 0x5a5a0000u + (uint32_t)mb;
    for (uint32_t nt = 1; nt <= 4; nt *= 4) {
        CK(q8bnpu_fill(h, va, (uint32_t)n, nt, value, &us));
        printf("fill %u thr: %.2f GB/s\n", nt, n / (us * 1e3));
    }
    uint64 fus;
    CK(q8bnpu_cache(h, va, (uint32_t)n, 1, &fus));
    printf("cache flush: %.3f ms (%.2f ms/GiB)\n", fus / 1e3, fus / 1e3 / (n / 1073741824.0));
    CK(kuMemcpyDtoH(buf, d, n));
    size_t wrong = 0;
    for (size_t i = 0; i < n / 4; i++) wrong += buf[i] != value + (uint32_t)i;
    printf("DSP fill seen by host (kuMemcpyDtoH): %zu of %zu words wrong\n", wrong, n / 4);
    bad |= wrong != 0;
    double um;
    CK(npu_unmap(fd, host, asz, va - (uint32_t)off, &um));
    printf("unmap: %.2f ms\n", um);
    free(buf);
    CK(kuMemFree(d));
    return bad;
}

/* ---- step N1q ---- */
struct gt { const uint8_t *data; uint64_t dim[4]; int nd, type; };
static int gguf_find(const char *path, const char *name, struct gt *out)
{
    int fd = open(path, O_RDONLY); if (fd < 0) { perror(path); return -1; }
    struct stat st; fstat(fd, &st);
    const uint8_t *m = mmap(0, st.st_size, PROT_READ, MAP_SHARED, fd, 0); if (m == MAP_FAILED) { perror("mmap"); return -1; }
    const uint8_t *p = m + 8;
#define RD(n) ({ uint64_t v_ = 0; memcpy(&v_, p, n); p += n; v_; })
    uint64_t nt = RD(8), nkv = RD(8);
    static const int tsz[13] = {1,1,2,2,4,4,4,1,0,0,8,8,8};
    for (uint64_t i = 0; i < nkv; i++) {
        uint64_t kl = RD(8); p += kl; int t = (int)RD(4);
        int stack[8], sp = 0; uint64_t cnt[8];
        stack[sp] = t; cnt[sp] = 1;
        while (sp >= 0) {
            if (cnt[sp] == 0) { sp--; continue; }
            cnt[sp]--; int tt = stack[sp];
            if (tt == 8) { uint64_t n = RD(8); p += n; }
            else if (tt == 9) { int et = (int)RD(4); uint64_t n = RD(8); stack[++sp] = et; cnt[sp] = n; }
            else p += tsz[tt];
        }
    }
    int found = -1; uint64_t off = 0;
    for (uint64_t i = 0; i < nt; i++) {
        uint64_t nl = RD(8); char nm[128] = {0}; memcpy(nm, p, nl < 127 ? nl : 127); p += nl;
        int nd = (int)RD(4); uint64_t d[4] = {1,1,1,1}; for (int j = 0; j < nd; j++) d[j] = RD(8);
        int ty = (int)RD(4); uint64_t o = RD(8);
        if (!strcmp(nm, name)) { found = 1; out->nd = nd; memcpy(out->dim, d, sizeof d); out->type = ty; off = o; }
    }
#undef RD
    if (found < 0) { fprintf(stderr, "tensor %s not found\n", name); return -1; }
    uint64_t data0 = ((uint64_t)(p - m) + 31) / 32 * 32;
    out->data = m + data0 + off;
    return 0;
}

struct dbuf { CUdeviceptr d; int fd; void *host; size_t off, size; uint32_t va; };
static void dbuf_make(struct dbuf *b, size_t n)
{
    CK(kuMemAlloc(&b->d, n));
    if (q8b_vk_export(b->d, &b->fd, &b->host, &b->off, &b->size)) { fprintf(stderr, "export failed\n"); exit(1); }
    double hm, dm;
    CK(npu_map(b->fd, b->host, b->size, &b->va, &hm, &dm));
    b->va += (uint32_t)b->off;
}
static void dbuf_free(struct dbuf *b) { CK(npu_unmap(b->fd, b->host, b->size, b->va - (uint32_t)b->off, NULL)); CK(kuMemFree(b->d)); }

static double gauss(uint32_t *s)
{
    double u1 = 0, u2;
    while (u1 == 0) { *s ^= *s << 13; *s ^= *s >> 17; *s ^= *s << 5; u1 = *s / 4294967296.0; }
    *s ^= *s << 13; *s ^= *s >> 17; *s ^= *s << 5; u2 = *s / 4294967296.0;
    return sqrt(-2 * log(u1)) * cos(6.283185307179586 * u2);
}

static int test_mm(const char *model, const char *tname, uint32_t M, uint32_t nth)
{
    struct gt t;
    if (gguf_find(model, tname, &t)) return 1;
    if (t.type != 8) { fprintf(stderr, "%s: type %d, need Q8_0 (8)\n", tname, t.type); return 1; }
    uint32_t K = (uint32_t)t.dim[0], N = (uint32_t)t.dim[1];
    size_t wbytes = (size_t)N * K / 32 * 34;
    printf("== mm %s: N %u x K %u, M %u, %u HVX threads\n", tname, N, K, M, nth);
    struct dbuf w, x, y;
    dbuf_make(&w, wbytes); dbuf_make(&x, (size_t)M * K * 4); dbuf_make(&y, (size_t)M * N * 4);
    uint8_t *pk = malloc(wbytes);
    q8_0_repack_units(pk, t.data, wbytes / 272);
    CK(kuMemcpyHtoD(w.d, pk, wbytes)); free(pk);
    /* activations: N(0,1), 1 % of the channels x10 (outlier channels), as after an RMS norm */
    float *xh = malloc((size_t)M * K * 4); uint32_t seed = 12345;
    float *chs = malloc(K * 4); for (uint32_t k = 0; k < K; k++) chs[k] = (k * 2654435761u >> 16) % 100 == 0 ? 10.0f : 1.0f;
    for (size_t i = 0; i < (size_t)M * K; i++) xh[i] = (float)gauss(&seed) * chs[i % K];
    CK(kuMemcpyHtoD(x.d, xh, (size_t)M * K * 4));
    CK(kuMemsetD8(y.d, 0xff, (size_t)M * N * 4));
    CK(kuCtxSynchronize());
    uint64 tt, ta, td, th, to;
    uint32_t dbg = getenv("Q8B_MMFLAGS") ? (uint32_t)strtoul(getenv("Q8B_MMFLAGS"), NULL, 0) : 0;
    if (dbg) for (int rep = 0; rep < 2; rep++) { int e = q8bnpu_mm_q8p(npu_handle(), w.va, N, K, x.va, K, M, y.va, N, nth, dbg, &tt, &ta, &td, &th, &to);
               printf("debug flags 0x%x -> 0x%x  (%llu %llu %llu %llu %llu)\n", dbg, e, tt, ta, td, th, to); }
    /* run 0 also invalidates W (once after upload); the last run skips all cache maintenance (cost check) */
    static const uint32_t fl[4] = { 7, 3, 3, 0 };
    uint32_t extra = getenv("Q8B_MMEXTRA") ? (uint32_t)strtoul(getenv("Q8B_MMEXTRA"), NULL, 0) : 0;   /* debug bits for every run */
    for (int rep = 0; rep < 4; rep++) {
        double t0 = now_ms();
        CK(q8bnpu_mm_q8p(npu_handle(), w.va, N, K, x.va, K, M, y.va, N, nth, fl[rep] | extra, &tt, &ta, &td, &th, &to));
        double wall = now_ms() - t0;
        printf("mm run %d (cache flags %u): DSP %.2f ms (act %.2f, pipelined steps %.2f; HMX busy %.2f, HVX worker 0 busy %.2f), host wall %.2f ms, %.2f TFLOPS (DSP time)\n",
               rep, fl[rep], tt / 1e3, ta / 1e3, td / 1e3, th / 1e3, to / 1e3, wall, 2.0 * M * N * K / (tt * 1e6));
    }
    float *yh = malloc((size_t)M * N * 4);
    CK(kuMemcpyDtoH(yh, y.d, (size_t)M * N * 4));
    /* references on every 8th column: fp64 with exact weights, and the GPU path's int8 activations (q8_quant.comp) in fp64 */
    int8_t *xq = malloc((size_t)M * K); float *xd = malloc((size_t)M * K / 32 * 4);
    for (size_t b = 0; b < (size_t)M * K / 32; b++) {
        float amax = 0; for (int i = 0; i < 32; i++) { float a = fabsf(xh[b * 32 + i]); if (a > amax) amax = a; }
        float d = amax / 127.0f, id = d > 0 ? 1.0f / d : 0;
        xd[b] = d; for (int i = 0; i < 32; i++) { float s = xh[b * 32 + i] * id; xq[b * 32 + i] = (int8_t)((s > 0) - (s < 0)) * (int8_t)floorf(fabsf(s) + 0.5f); }
    }
    double se_n = 0, se_g = 0, sr = 0, mx_n = 0, mx_g = 0; size_t cnt = 0, bad = 0;
    double *wr = malloc(K * sizeof(double));
    for (uint32_t j = 0; j < N; j += 8) {
        const uint8_t *row = t.data + (size_t)j * K / 32 * 34;
        for (uint32_t b = 0; b < K / 32; b++) { double d = (double)*(const __fp16 *)(row + b * 34); for (int i = 0; i < 32; i++) wr[b * 32 + i] = d * (int8_t)row[b * 34 + 2 + i]; }
        for (uint32_t i = 0; i < M; i++) {
            const float *xr = xh + (size_t)i * K; double r = 0, g = 0;
            for (uint32_t k = 0; k < K; k++) r += wr[k] * xr[k];
            for (uint32_t b = 0; b < K / 32; b++) {
                double d = (double)*(const __fp16 *)(row + b * 34); long s = 0;
                for (int q = 0; q < 32; q++) s += (int8_t)row[b * 34 + 2 + q] * xq[(size_t)i * K + b * 32 + q];
                g += d * xd[(size_t)i * K / 32 + b] * s;
            }
            double yn = yh[(size_t)i * N + j];
            if (!isfinite(yn)) bad++;
            se_n += (yn - r) * (yn - r); se_g += (g - r) * (g - r); sr += r * r; cnt++;
            if (fabs(yn - r) > mx_n) mx_n = fabs(yn - r);
            if (fabs(g - r) > mx_g) mx_g = fabs(g - r);
        }
    }
    double rms = sqrt(sr / cnt);
    printf("error vs fp64 (%zu outputs, rms %.4g): NPU fp16 NMSE %.3e max %.3e rms | GPU int8 path NMSE %.3e max %.3e rms | non-finite %zu\n",
           cnt, rms, se_n / sr, mx_n / rms, se_g / sr, mx_g / rms, bad);
    free(wr); free(xq); free(xd); free(yh); free(xh); free(chs);
    dbuf_free(&w); dbuf_free(&x); dbuf_free(&y);
    return bad != 0 || se_n / sr > 1e-3;
}

/* how much can be mapped into the DSP at once: map pieces of MB MiB until a map fails (at most 64 pieces), then unmap all */
static int test_maptotal(size_t mb)
{
    struct { CUdeviceptr d; int fd; void *host; size_t off, size; uint32_t va; } b[64];
    int n = 0;
    for (; n < 64; n++) {
        if (kuMemAlloc(&b[n].d, mb << 20)) { printf("maptotal: GPU alloc %d failed\n", n); break; }
        if (q8b_vk_export(b[n].d, &b[n].fd, &b[n].host, &b[n].off, &b[n].size)) { printf("maptotal: export %d failed\n", n); kuMemFree(b[n].d); break; }
        double hm, dm;
        if (npu_map(b[n].fd, b[n].host, b[n].size, &b[n].va, &hm, &dm)) { kuMemFree(b[n].d); break; }
        printf("maptotal: piece %d mapped at DSP va 0x%08x (%.2f ms)\n", n, b[n].va, hm + dm);
    }
    printf("maptotal: %d pieces of %zu MiB = %zu MiB mapped at once\n", n, mb, n * mb);
    for (int i = 0; i < n; i++) { npu_unmap(b[i].fd, b[i].host, b[i].size, b[i].va, NULL); kuMemFree(b[i].d); }
    return n == 0;
}

int main(int argc, char **argv)
{
    setenv("Q4E_DMABUF", "1", 1);
    CK(kuInit(0)); CUdevice dev; CK(kuDeviceGet(&dev, 0)); CUcontext ctx; CK(kuCtxCreate(&ctx, 0, dev));
    double t0 = now_ms();
    CK(npu_open(1));
    printf("npu_open: %.1f ms\n", now_ms() - t0);
    int bad = 0;
    if (argc >= 3 && !strcmp(argv[1], "maptotal")) bad = test_maptotal((size_t)atol(argv[2]));
    else if (argc >= 5 && !strcmp(argv[1], "mm")) bad = test_mm(argv[2], argv[3], (uint32_t)atoi(argv[4]), argc > 5 ? (uint32_t)atoi(argv[5]) : 4);
    else if (argc < 2) { size_t def[] = {16, 128, 448};   /* 512 MiB fails in fastrpc_mmap (largest single map 448) */ for (int i = 0; i < 3; i++) bad |= test_one(def[i]); }
    else for (int i = 1; i < argc; i++) bad |= test_one((size_t)atol(argv[i]));
    npu_close();
    printf(bad ? "RESULT: FAIL\n" : "RESULT: PASS\n");
    return bad;
}
