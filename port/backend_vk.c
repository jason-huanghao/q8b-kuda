/*
 * backend_vk.c - KUDA hardware backend on Vulkan (Linux / Mesa Turnip).
 *
 * Replaces the EwokOS Q8B BSP (backend.c + image.c, ~10 g2d_* calls) with the same struct kuda_backend contract:
 *   device pointer (CUdeviceptr) = Vulkan buffer device address (VK_KHR_buffer_device_address), because Turnip caps a
 *   storage-buffer *binding* at 128 MiB (maxStorageBufferRange) while the model is 2.3 GiB;
 *   kernel launch = vkCmdPushConstants(pointers + scalars + null-mask) + vkCmdDispatch, recorded into one open command
 *   buffer and submitted at the next sync point (memcpy/free/synchronize/event) - the same deferred model as q8b.
 *   module image = KVK1 (SPIR-V + launch records) produced by port/convert_shaders.py from the author's own record table.
 * Environment: KUDA_VK_DEVICE (substring of device name, default "Turnip"; "llvmpipe" runs the same SPIR-V on CPU),
 *   KUDA_VK_VALIDATE=1 (Khronos validation layer), KUDA_VK_SYNC=1 (submit+wait after every launch: fault bisection),
 *   KUDA_VK_NOCHECK=1 (skip pointer-containment check), KUDA_VK_MEMTYPE=<idx> (force memory type).
 */
#include "internal.h"
#include "kuda_vk_image.h"
#include <vulkan/vulkan.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

static double now_s(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }

#define MAX_BATCH 4096u
#define ALLOC_ALIGN 256u

struct vk_alloc {
    uint64_t addr;
    size_t size;
    VkBuffer buf;
    VkDeviceMemory mem;
    uint8_t *map;
    int fd;   /* dma-buf fd once exported (Q4E_DMABUF=1), else -1 */
};

struct vk_global {
    int ready, ndev;
    VkInstance inst;
    VkPhysicalDevice pd;
    VkDevice dev;
    VkQueue q;
    uint32_t qf;
    VkPhysicalDeviceMemoryProperties mp;
    char name[256];
    uint64_t heap_bytes;
    int nocheck, sync_each, validate, prof;
    double ts_period_ns;
    PFN_vkGetBufferDeviceAddress get_addr;
    int dmabuf;   /* Q4E_DMABUF=1: every allocation exportable as a dma-buf (the Hexagon NPU maps them, moe/npu) */
    PFN_vkGetMemoryFdKHR get_fd;
    struct vk_ctx *ctx0;   /* first context, for q8b_vk_export */
} G;

struct vk_ctx {
    struct vk_alloc *allocs;   /* sorted by addr */
    size_t nallocs, cap;
    uint64_t used;
    VkCommandPool pool;
    VkCommandBuffer cb;
    VkFence fence;
    int recording;
    uint32_t npending;
    VkPipeline bound;
    struct vk_alloc dummy;     /* target for NULL pointer params (mirrors q8b's uniform canvas) */
    const char *pending_names[MAX_BATCH];
    uint32_t pending_g[MAX_BATCH];
    uint32_t pending_s[MAX_BATCH];   /* last scalar param (K for the GEMV family): separates shapes in KUDA_VK_PROF */
    /* KUDA_VK_PROF=1: per-kernel GPU time from timestamp queries + host/GPU time split */
    VkQueryPool qp;
    uint32_t nq;
    struct { const char *name; uint32_t g, s; double ns; uint64_t n; } ks[160];
    int nks;
    double gpu_span_ns, wait_s, gap_s, last_end;
    uint64_t nflush, nlaunch;
};

struct vk_mod {
    uint32_t count;
    VkShaderModule sm[KUDA_MAX_KERNELS];
    VkPipelineLayout pl[KUDA_MAX_KERNELS];
    VkPipeline pipe[KUDA_MAX_KERNELS];
};

#define VK_OK(x) do { VkResult r_ = (x); if (r_ != VK_SUCCESS) { \
    fprintf(stderr, "kuda-vk: %s:%d %s -> %d\n", __FILE__, __LINE__, #x, (int)r_); return KUDA_ERROR_LAUNCH_FAILED; } } while (0)

static const char *env(const char *n) { const char *v = getenv(n); return v && *v ? v : NULL; }

/* ---------------------------------------------------------------- device */
static int vk_probe(void)
{
    if (G.ready)
        return G.ndev;
    G.ready = 1;
    G.validate = env("KUDA_VK_VALIDATE") != NULL;
    G.nocheck = env("KUDA_VK_NOCHECK") != NULL;
    G.sync_each = env("KUDA_VK_SYNC") != NULL;
    G.prof = env("KUDA_VK_PROF") != NULL;
    const char *layers[1] = { "VK_LAYER_KHRONOS_validation" };
    VkApplicationInfo ai = { VK_STRUCTURE_TYPE_APPLICATION_INFO, 0, "kuda-vk", 1, "kuda", 1, VK_API_VERSION_1_2 };
    VkInstanceCreateInfo ici = { VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, 0, 0, &ai, G.validate ? 1u : 0u, layers };
    if (vkCreateInstance(&ici, 0, &G.inst) != VK_SUCCESS)
        return 0;
    uint32_t n = 0;
    vkEnumeratePhysicalDevices(G.inst, &n, 0);
    VkPhysicalDevice pds[16];
    if (n > 16) n = 16;
    vkEnumeratePhysicalDevices(G.inst, &n, pds);
    const char *want = env("KUDA_VK_DEVICE") ? env("KUDA_VK_DEVICE") : "Turnip";
    for (uint32_t i = 0; i < n; i++) {
        VkPhysicalDeviceProperties p;
        vkGetPhysicalDeviceProperties(pds[i], &p);
        if (strstr(p.deviceName, want)) { G.pd = pds[i]; snprintf(G.name, sizeof G.name, "%s", p.deviceName); break; }
    }
    if (!G.pd)
        return 0;
    vkGetPhysicalDeviceMemoryProperties(G.pd, &G.mp);
    G.heap_bytes = G.mp.memoryHeaps[0].size;
    uint32_t qn = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(G.pd, &qn, 0);
    VkQueueFamilyProperties qp[16];
    if (qn > 16) qn = 16;
    vkGetPhysicalDeviceQueueFamilyProperties(G.pd, &qn, qp);
    int found = 0;
    for (uint32_t i = 0; i < qn; i++)
        if (qp[i].queueFlags & VK_QUEUE_COMPUTE_BIT) { G.qf = i; found = 1; break; }
    if (!found)
        return 0;
    float pr = 1;
    VkDeviceQueueCreateInfo qi = { VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, 0, 0, G.qf, 1, &pr };
    /* VK_KHR_shader_integer_dot_product (OpSUDot on packed 4x8): used by the int8 prefill GEMM; enabled only when the driver has it */
    uint32_t ne = 0; int has_dot = 0;
    vkEnumerateDeviceExtensionProperties(G.pd, 0, &ne, 0);
    if (ne) { VkExtensionProperties *ep = malloc(ne * sizeof *ep); vkEnumerateDeviceExtensionProperties(G.pd, 0, &ne, ep);
        for (uint32_t i = 0; i < ne; i++) if (!strcmp(ep[i].extensionName, "VK_KHR_shader_integer_dot_product")) has_dot = 1; free(ep); }
    VkPhysicalDeviceShaderIntegerDotProductFeatures dotf = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_FEATURES, 0, VK_TRUE };
    VkPhysicalDeviceBufferDeviceAddressFeatures bda = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES, has_dot ? (void *)&dotf : 0, VK_TRUE };
    const char *dev_ext[3]; uint32_t n_ext = 0;
    if (has_dot) dev_ext[n_ext++] = "VK_KHR_shader_integer_dot_product";
    G.dmabuf = getenv("Q4E_DMABUF") && atoi(getenv("Q4E_DMABUF")) != 0;
    if (G.dmabuf) { dev_ext[n_ext++] = "VK_KHR_external_memory_fd"; dev_ext[n_ext++] = "VK_EXT_external_memory_dma_buf"; }
    VkDeviceCreateInfo di = { VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, &bda, 0, 1, &qi, 0, 0, n_ext, n_ext ? dev_ext : 0 };
    if (vkCreateDevice(G.pd, &di, 0, &G.dev) != VK_SUCCESS)
        return 0;
    vkGetDeviceQueue(G.dev, G.qf, 0, &G.q);
    G.get_addr = (PFN_vkGetBufferDeviceAddress)vkGetDeviceProcAddr(G.dev, "vkGetBufferDeviceAddress");
    if (G.dmabuf) G.get_fd = (PFN_vkGetMemoryFdKHR)vkGetDeviceProcAddr(G.dev, "vkGetMemoryFdKHR");
    if (!G.get_addr)
        return 0;
    G.ndev = 1;
    return 1;
}

static CUresult vk_device_name(CUdevice dev, char *name, int len)
{
    (void)dev;
    snprintf(name, (size_t)len, "%s (KUDA-Vulkan)", G.name);
    return KUDA_SUCCESS;
}

/* same numbers as the Q8B BSP so the engine makes identical launch-geometry decisions */
CUresult kuda_sim_device_attr(CUdevice_attribute attrib, int *pi)
{
    switch (attrib) {
    case KU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK:
    case KU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_X: *pi = 1024; break;
    case KU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_Y:
    case KU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_Z: *pi = 256; break;
    case KU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_X: *pi = 0x7fffffff; break;
    case KU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_Y:
    case KU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_Z: *pi = 65535; break;
    case KU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK:
    case KU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN:
    case KU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_MULTIPROCESSOR: *pi = 32768; break;
    case KU_DEVICE_ATTRIBUTE_TOTAL_CONSTANT_MEMORY: *pi = 65536; break;
    case KU_DEVICE_ATTRIBUTE_WARP_SIZE: *pi = 64; break;
    case KU_DEVICE_ATTRIBUTE_MAX_REGISTERS_PER_BLOCK:
    case KU_DEVICE_ATTRIBUTE_MAX_REGISTERS_PER_MULTIPROCESSOR: *pi = 65536; break;
    case KU_DEVICE_ATTRIBUTE_CLOCK_RATE: *pi = 0; break;
    case KU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT: *pi = 8; break;
    case KU_DEVICE_ATTRIBUTE_INTEGRATED:
    case KU_DEVICE_ATTRIBUTE_UNIFIED_ADDRESSING: *pi = 1; break;
    case KU_DEVICE_ATTRIBUTE_CAN_MAP_HOST_MEMORY:
    case KU_DEVICE_ATTRIBUTE_CONCURRENT_KERNELS:
    case KU_DEVICE_ATTRIBUTE_ASYNC_ENGINE_COUNT:
    case KU_DEVICE_ATTRIBUTE_COOPERATIVE_LAUNCH:
    case KU_DEVICE_ATTRIBUTE_RESERVED_SHARED_MEMORY_PER_BLOCK: *pi = 0; break;
    case KU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_MULTIPROCESSOR: *pi = 4096; break;
    case KU_DEVICE_ATTRIBUTE_MAX_BLOCKS_PER_MULTIPROCESSOR: *pi = 32; break;
    case KU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR: *pi = 6; break;
    case KU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR: *pi = 0; break;
    default: return KUDA_ERROR_INVALID_VALUE;
    }
    return KUDA_SUCCESS;
}
int kuda_sim_arch_ok(int arch) { (void)arch; return 1; }

static CUresult vk_device_attr(CUdevice dev, CUdevice_attribute a, int *pi) { (void)dev; return kuda_sim_device_attr(a, pi); }
static CUresult vk_device_total_mem(CUdevice dev, size_t *bytes) { (void)dev; *bytes = (size_t)G.heap_bytes; return KUDA_SUCCESS; }

/* ---------------------------------------------------------------- memory */
static uint32_t pick_memtype(uint32_t bits)
{
    const char *f = env("KUDA_VK_MEMTYPE");
    if (f) { uint32_t i = (uint32_t)atoi(f); if (bits & (1u << i)) return i; }
    const VkMemoryPropertyFlags pref[3] = {
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT };
    for (int p = 0; p < 3; p++)
        for (uint32_t i = 0; i < G.mp.memoryTypeCount; i++)
            if ((bits & (1u << i)) && (G.mp.memoryTypes[i].propertyFlags & pref[p]) == pref[p])
                return i;
    return UINT32_MAX;
}

static CUresult raw_alloc(struct vk_alloc *a, size_t bytes)
{
    size_t sz = (bytes + ALLOC_ALIGN - 1) & ~(size_t)(ALLOC_ALIGN - 1);
    a->fd = -1;
    VkExternalMemoryBufferCreateInfo xb = { VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO, 0, VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT };
    VkBufferCreateInfo bi = { VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, G.dmabuf ? &xb : 0, 0, sz,
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT, VK_SHARING_MODE_EXCLUSIVE };
    if (vkCreateBuffer(G.dev, &bi, 0, &a->buf) != VK_SUCCESS)
        return KUDA_ERROR_OUT_OF_MEMORY;
    VkMemoryRequirements mr;
    vkGetBufferMemoryRequirements(G.dev, a->buf, &mr);
    uint32_t mt = pick_memtype(mr.memoryTypeBits);
    VkExportMemoryAllocateInfo xm = { VK_STRUCTURE_TYPE_EXPORT_MEMORY_ALLOCATE_INFO, 0, VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT };
    VkMemoryAllocateFlagsInfo fl = { VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO, G.dmabuf ? &xm : 0, VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT };
    VkMemoryAllocateInfo mi = { VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, &fl, mr.size, mt };
    if (mt == UINT32_MAX || vkAllocateMemory(G.dev, &mi, 0, &a->mem) != VK_SUCCESS) {
        vkDestroyBuffer(G.dev, a->buf, 0);
        return KUDA_ERROR_OUT_OF_MEMORY;
    }
    if (vkBindBufferMemory(G.dev, a->buf, a->mem, 0) != VK_SUCCESS ||
        vkMapMemory(G.dev, a->mem, 0, VK_WHOLE_SIZE, 0, (void **)&a->map) != VK_SUCCESS) {
        vkFreeMemory(G.dev, a->mem, 0);
        vkDestroyBuffer(G.dev, a->buf, 0);
        return KUDA_ERROR_OUT_OF_MEMORY;
    }
    VkBufferDeviceAddressInfo da = { VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO, 0, a->buf };
    a->addr = G.get_addr(G.dev, &da);
    a->size = sz;
    memset(a->map, 0, sz);
    return KUDA_SUCCESS;
}
static void raw_free(struct vk_alloc *a)
{
    if (a->fd >= 0) { close(a->fd); a->fd = -1; }
    vkUnmapMemory(G.dev, a->mem);
    vkFreeMemory(G.dev, a->mem, 0);
    vkDestroyBuffer(G.dev, a->buf, 0);
    memset(a, 0, sizeof *a);
}

/* index of the allocation containing [ptr, ptr+bytes), or -1 */
static long find_idx(struct vk_ctx *c, uint64_t ptr, size_t bytes)
{
    size_t lo = 0, hi = c->nallocs;
    while (lo < hi) {
        size_t mid = (lo + hi) / 2;
        if (c->allocs[mid].addr <= ptr) lo = mid + 1; else hi = mid;
    }
    if (!lo) return -1;
    struct vk_alloc *a = &c->allocs[lo - 1];
    if (ptr - a->addr > a->size || bytes > a->size - (size_t)(ptr - a->addr)) return -1;
    return (long)(lo - 1);
}
static uint8_t *host_ptr(struct vk_ctx *c, uint64_t ptr, size_t bytes)
{
    long i = find_idx(c, ptr, bytes);
    return i < 0 ? NULL : c->allocs[i].map + (ptr - c->allocs[i].addr);
}

/* ------------------------------------------------------- command stream */
static CUresult flush(struct vk_ctx *c)
{
    if (!c->recording)
        return KUDA_SUCCESS;
    c->recording = 0;
    uint32_t n = c->npending;
    c->npending = 0;
    c->bound = VK_NULL_HANDLE;
    VK_OK(vkEndCommandBuffer(c->cb));
    VkSubmitInfo si = { VK_STRUCTURE_TYPE_SUBMIT_INFO, 0, 0, 0, 0, 1, &c->cb };
    double t0 = G.prof ? now_s() : 0;
    VkResult r = vkQueueSubmit(G.q, 1, &si, c->fence);
    if (r == VK_SUCCESS)
        r = vkWaitForFences(G.dev, 1, &c->fence, VK_TRUE, ~0ull);
    if (G.prof && r == VK_SUCCESS) {
        double t1 = now_s();
        if (c->last_end > 0) c->gap_s += t0 - c->last_end;
        c->wait_s += t1 - t0; c->last_end = t1; c->nflush++; c->nlaunch += n;
        static uint64_t ts[2 * MAX_BATCH];
        if (c->nq && vkGetQueryPoolResults(G.dev, c->qp, 0, c->nq, sizeof ts, ts, 8, VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT) == VK_SUCCESS) {
            c->gpu_span_ns += (double)(ts[c->nq - 1] - ts[0]) * G.ts_period_ns;
            for (uint32_t i = 0; i < n && 2 * i + 1 < c->nq; i++) {
                const char *nm = c->pending_names[i]; int k;
                for (k = 0; k < c->nks && !(c->ks[k].name == nm && c->ks[k].g == c->pending_g[i] && c->ks[k].s == c->pending_s[i]); k++) ;
                if (k == c->nks && c->nks < 160) { c->ks[k].name = nm; c->ks[k].g = c->pending_g[i]; c->ks[k].s = c->pending_s[i]; c->nks++; }
                if (k < 160) { c->ks[k].ns += (double)(ts[2 * i + 1] - ts[2 * i]) * G.ts_period_ns; c->ks[k].n++; }
            }
        }
    }
    if (r != VK_SUCCESS) {
        fprintf(stderr, "kuda-vk: submit/wait failed rc=%d (batch of %u launches; last kernels:", (int)r, n);
        for (uint32_t i = n > 8 ? n - 8 : 0; i < n; i++) fprintf(stderr, " %s", c->pending_names[i]);
        fprintf(stderr, ")\n");
        return KUDA_ERROR_LAUNCH_FAILED;
    }
    vkResetFences(G.dev, 1, &c->fence);
    vkResetCommandBuffer(c->cb, 0);
    return KUDA_SUCCESS;
}

static CUresult vk_ctx_create(CUcontext ctx)
{
    struct vk_ctx *c = calloc(1, sizeof *c);
    if (!c) return KUDA_ERROR_OUT_OF_MEMORY;
    if (!G.ctx0) G.ctx0 = c;
    VkCommandPoolCreateInfo pi = { VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, 0, VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT, G.qf };
    VkFenceCreateInfo fi = { VK_STRUCTURE_TYPE_FENCE_CREATE_INFO };
    if (vkCreateCommandPool(G.dev, &pi, 0, &c->pool) != VK_SUCCESS) { free(c); return KUDA_ERROR_UNKNOWN; }
    VkCommandBufferAllocateInfo ca = { VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, 0, c->pool, VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1 };
    if (vkAllocateCommandBuffers(G.dev, &ca, &c->cb) != VK_SUCCESS || vkCreateFence(G.dev, &fi, 0, &c->fence) != VK_SUCCESS) {
        vkDestroyCommandPool(G.dev, c->pool, 0); free(c); return KUDA_ERROR_UNKNOWN;
    }
    if (raw_alloc(&c->dummy, 256) != KUDA_SUCCESS) { vkDestroyCommandPool(G.dev, c->pool, 0); free(c); return KUDA_ERROR_OUT_OF_MEMORY; }
    if (G.prof) {
        VkPhysicalDeviceProperties pp; vkGetPhysicalDeviceProperties(G.pd, &pp);
        G.ts_period_ns = pp.limits.timestampPeriod;
        VkQueryPoolCreateInfo qi = { VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO, 0, 0, VK_QUERY_TYPE_TIMESTAMP, 2 * MAX_BATCH };
        if (vkCreateQueryPool(G.dev, &qi, 0, &c->qp) != VK_SUCCESS) { G.prof = 0; fprintf(stderr, "kuda-vk: prof query pool failed\n"); }
    }
    ctx->be_priv = c;
    return KUDA_SUCCESS;
}
static CUresult vk_ctx_sync(CUcontext ctx) { return flush(ctx->be_priv); }
static CUresult vk_ctx_destroy(CUcontext ctx)
{
    struct vk_ctx *c = ctx->be_priv;
    flush(c);
    if (G.prof) {
        double sum = 0; for (int k = 0; k < c->nks; k++) sum += c->ks[k].ns;
        fprintf(stderr, "kuda-vk PROF: flushes=%llu launches=%llu | sum(kernel)=%.1f ms  gpu_span=%.1f ms  submit+wait=%.1f ms  host_gap=%.1f ms\n",
                (unsigned long long)c->nflush, (unsigned long long)c->nlaunch, sum * 1e-6, c->gpu_span_ns * 1e-6, c->wait_s * 1e3, c->gap_s * 1e3);
        for (int pass = 0; pass < c->nks; pass++) {   /* selection sort by total ns */
            int b = pass; for (int k = pass + 1; k < c->nks; k++) if (c->ks[k].ns > c->ks[b].ns) b = k;
            typeof(c->ks[0]) t = c->ks[pass]; c->ks[pass] = c->ks[b]; c->ks[b] = t;
            fprintf(stderr, "kuda-vk PROF kernel %-30s g=%-6u s=%-6u n=%-6llu total=%9.2f ms  avg=%8.2f us  %5.1f%%\n", c->ks[pass].name, c->ks[pass].g, c->ks[pass].s,
                    (unsigned long long)c->ks[pass].n, c->ks[pass].ns * 1e-6, c->ks[pass].ns / c->ks[pass].n * 1e-3, 100.0 * c->ks[pass].ns / sum);
        }
    }
    for (size_t i = 0; i < c->nallocs; i++) raw_free(&c->allocs[i]);
    raw_free(&c->dummy);
    vkDestroyFence(G.dev, c->fence, 0);
    vkDestroyCommandPool(G.dev, c->pool, 0);
    free(c->allocs); free(c);
    ctx->be_priv = NULL;
    return KUDA_SUCCESS;
}

/* --------------------------------------------------------------- modules */
static CUresult vk_module_load_image(CUmodule mod, const void *image, size_t size_hint)
{
    struct kvk_header h;
    memcpy(&h, image, sizeof h);
    if (h.magic != KVK_MAGIC || h.version != KVK_VERSION || h.header_bytes != sizeof h || h.kernel_count == 0 ||
        h.kernel_count > KUDA_MAX_KERNELS || h.total_bytes < sizeof h || (size_hint != (size_t)-1 && size_hint < h.total_bytes))
        return KUDA_ERROR_INVALID_IMAGE;
    size_t size = h.total_bytes;
    if (sizeof h + (size_t)h.kernel_count * sizeof(struct kvk_record) > size)
        return KUDA_ERROR_INVALID_IMAGE;
    uint8_t *copy = malloc(size);
    struct vk_mod *vm = calloc(1, sizeof *vm);
    if (!copy || !vm) { free(copy); free(vm); return KUDA_ERROR_OUT_OF_MEMORY; }
    memcpy(copy, image, size);
    vm->count = h.kernel_count;
    const struct kvk_record *recs = (const struct kvk_record *)(copy + sizeof h);
    for (uint32_t i = 0; i < h.kernel_count; i++) {
        const struct kvk_record *r = &recs[i];
        if (r->name[KVK_NAME_MAX - 1] || r->nparams == 0 || r->nparams > KVK_MAX_PARAMS || r->pointer_count > KVK_MAX_PTR ||
            r->push_bytes > 128 || (r->spv_offset & 3) || r->spv_bytes < 20 || (r->spv_bytes & 3) ||
            (size_t)r->spv_offset + r->spv_bytes > size || r->local_size[0] * r->local_size[1] * r->local_size[2] > 256u)
            goto invalid;
        for (unsigned p = 0; p < r->nparams; p++)
            if (r->params[p].ordinal != p || (r->params[p].size != 4 && r->params[p].size != 8)) goto invalid;
        for (unsigned p = 0; p < r->pointer_count; p++)
            if (r->pointer_ordinals[p] >= r->nparams || r->params[r->pointer_ordinals[p]].size != 8) goto invalid;
        for (unsigned p = 0; p < r->scalar_count; p++)
            if (r->scalars[p].ordinal >= r->nparams || r->params[r->scalars[p].ordinal].size != 4 ||
                r->scalars[p].push_off + 4u > r->push_bytes) goto invalid;
        struct kuda_kernel_info *k = &mod->kernels[i];
        memcpy(k->name, r->name, sizeof k->name);
        k->nparams = r->nparams; k->param_base = 0; k->param_total = (uint16_t)r->param_total;
        k->shared_size = r->shared_size; k->frame_size = 0; k->reg_count = 0; k->cbank0_size = r->param_total;
        for (unsigned p = 0; p < r->nparams; p++) {
            k->params[p].ordinal = r->params[p].ordinal; k->params[p].offset = r->params[p].offset; k->params[p].size = r->params[p].size;
        }
        VkShaderModuleCreateInfo si = { VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, 0, 0, r->spv_bytes, (const uint32_t *)(copy + r->spv_offset) };
        VkPushConstantRange pcr = { VK_SHADER_STAGE_COMPUTE_BIT, 0, r->push_bytes ? r->push_bytes : 4 };
        VkPipelineLayoutCreateInfo pli = { VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, 0, 0, 0, 0, 1, &pcr };
        if (vkCreateShaderModule(G.dev, &si, 0, &vm->sm[i]) != VK_SUCCESS ||
            vkCreatePipelineLayout(G.dev, &pli, 0, &vm->pl[i]) != VK_SUCCESS) goto vkfail;
        VkComputePipelineCreateInfo ci = { VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO, 0, 0,
            { VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, 0, 0, VK_SHADER_STAGE_COMPUTE_BIT, vm->sm[i], "main" }, vm->pl[i] };
        if (vkCreateComputePipelines(G.dev, 0, 1, &ci, 0, &vm->pipe[i]) != VK_SUCCESS) goto vkfail;
    }
    mod->image_copy = copy; mod->image_size = size; mod->arch = 0; mod->nkernels = (int)h.kernel_count; mod->be_priv = vm;
    return KUDA_SUCCESS;
vkfail:
    fprintf(stderr, "kuda-vk: pipeline creation failed\n");
    mod->be_priv = vm; mod->nkernels = (int)h.kernel_count; mod->image_copy = copy;
    /* fallthrough to cleanup via unload below */
    for (uint32_t i = 0; i < vm->count; i++) {
        if (vm->pipe[i]) vkDestroyPipeline(G.dev, vm->pipe[i], 0);
        if (vm->pl[i]) vkDestroyPipelineLayout(G.dev, vm->pl[i], 0);
        if (vm->sm[i]) vkDestroyShaderModule(G.dev, vm->sm[i], 0);
    }
    mod->be_priv = NULL; mod->image_copy = NULL; mod->nkernels = 0;
    free(copy); free(vm);
    return KUDA_ERROR_LAUNCH_FAILED;
invalid:
    free(copy); free(vm);
    return KUDA_ERROR_INVALID_IMAGE;
}
static CUresult vk_module_load(CUmodule mod) { (void)mod; return KUDA_SUCCESS; }
static CUresult vk_module_unload(CUmodule mod)
{
    struct vk_mod *vm = mod->be_priv;
    if (!vm) return KUDA_SUCCESS;
    if (mod->ctx) flush(mod->ctx->be_priv);
    vkDeviceWaitIdle(G.dev);
    for (uint32_t i = 0; i < vm->count; i++) {
        if (vm->pipe[i]) vkDestroyPipeline(G.dev, vm->pipe[i], 0);
        if (vm->pl[i]) vkDestroyPipelineLayout(G.dev, vm->pl[i], 0);
        if (vm->sm[i]) vkDestroyShaderModule(G.dev, vm->sm[i], 0);
    }
    free(vm);
    mod->be_priv = NULL;
    return KUDA_SUCCESS;
}

/* -------------------------------------------------------- memory API */
/* q8b_vk_export: the dma-buf behind a device pointer (Q4E_DMABUF=1 only), for mapping into the Hexagon DSP (moe/npu).
   -> 0 and *fd (owned by the backend, closed when the memory is freed), *host = host mapping of the whole allocation, *off = p - start, *size = allocation size; -1 if unavailable. */
int q8b_vk_export(CUdeviceptr p, int *fd, void **host, size_t *off, size_t *size)
{
    struct vk_ctx *c = G.ctx0;
    if (!G.dmabuf || !G.get_fd || !c) return -1;
    long i = find_idx(c, (uint64_t)p, 1);
    if (i < 0) return -1;
    struct vk_alloc *a = &c->allocs[i];
    if (a->fd < 0) {
        VkMemoryGetFdInfoKHR gi = { VK_STRUCTURE_TYPE_MEMORY_GET_FD_INFO_KHR, 0, a->mem, VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT };
        int f = -1;
        if (G.get_fd(G.dev, &gi, &f) != VK_SUCCESS || f < 0) return -1;
        a->fd = f;
    }
    *fd = a->fd; *host = a->map; *off = (size_t)((uint64_t)p - a->addr); *size = a->size;
    return 0;
}
static CUresult vk_mem_alloc(CUcontext ctx, CUdeviceptr *dptr, size_t bytes)
{
    struct vk_ctx *c = ctx->be_priv;
    if (bytes > 0xffffffffull - ALLOC_ALIGN || bytes > G.heap_bytes - c->used) return KUDA_ERROR_OUT_OF_MEMORY;
    struct vk_alloc a;
    CUresult rc = raw_alloc(&a, bytes);
    if (rc) return rc;
    if (c->nallocs == c->cap) {
        size_t nc = c->cap ? c->cap * 2 : 256;
        struct vk_alloc *na = realloc(c->allocs, nc * sizeof *na);
        if (!na) { raw_free(&a); return KUDA_ERROR_OUT_OF_MEMORY; }
        c->allocs = na; c->cap = nc;
    }
    size_t pos = c->nallocs;
    while (pos > 0 && c->allocs[pos - 1].addr > a.addr) { c->allocs[pos] = c->allocs[pos - 1]; pos--; }
    c->allocs[pos] = a; c->nallocs++;
    c->used += a.size;
    *dptr = (CUdeviceptr)a.addr;
    return KUDA_SUCCESS;
}
static CUresult vk_mem_free(CUcontext ctx, CUdeviceptr dptr)
{
    struct vk_ctx *c = ctx->be_priv;
    CUresult fr = flush(c);
    if (fr) return fr;
    long i = find_idx(c, dptr, 0);
    if (i < 0 || c->allocs[i].addr != dptr) return KUDA_ERROR_INVALID_VALUE;
    c->used -= c->allocs[i].size;
    raw_free(&c->allocs[i]);
    memmove(&c->allocs[i], &c->allocs[i + 1], (c->nallocs - (size_t)i - 1) * sizeof *c->allocs);
    c->nallocs--;
    return KUDA_SUCCESS;
}
static CUresult vk_mem_info(CUcontext ctx, size_t *fr, size_t *total)
{
    struct vk_ctx *c = ctx->be_priv;
    *total = (size_t)G.heap_bytes; *fr = *total - (size_t)c->used;
    return KUDA_SUCCESS;
}
static CUresult vk_h2d(CUcontext ctx, CUdeviceptr dst, const void *src, size_t n)
{
    struct vk_ctx *c = ctx->be_priv; CUresult fr = flush(c); if (fr) return fr;
    uint8_t *p = host_ptr(c, dst, n); if (!p) return KUDA_ERROR_INVALID_VALUE;
    memcpy(p, src, n); return KUDA_SUCCESS;
}
static CUresult vk_d2h(CUcontext ctx, void *dst, CUdeviceptr src, size_t n)
{
    struct vk_ctx *c = ctx->be_priv; CUresult fr = flush(c); if (fr) return fr;
    uint8_t *p = host_ptr(c, src, n); if (!p) return KUDA_ERROR_INVALID_VALUE;
    memcpy(dst, p, n); return KUDA_SUCCESS;
}
static CUresult vk_d2d(CUcontext ctx, CUdeviceptr dst, CUdeviceptr src, size_t n)
{
    struct vk_ctx *c = ctx->be_priv; CUresult fr = flush(c); if (fr) return fr;
    uint8_t *d = host_ptr(c, dst, n), *s = host_ptr(c, src, n); if (!d || !s) return KUDA_ERROR_INVALID_VALUE;
    memmove(d, s, n); return KUDA_SUCCESS;
}
static CUresult vk_set8(CUcontext ctx, CUdeviceptr dst, unsigned char v, size_t n)
{
    struct vk_ctx *c = ctx->be_priv; CUresult fr = flush(c); if (fr) return fr;
    uint8_t *p = host_ptr(c, dst, n); if (!p) return KUDA_ERROR_INVALID_VALUE;
    memset(p, v, n); return KUDA_SUCCESS;
}
static CUresult vk_set32(CUcontext ctx, CUdeviceptr dst, unsigned int v, size_t count)
{
    struct vk_ctx *c = ctx->be_priv; CUresult fr = flush(c); if (fr) return fr;
    if ((dst & 3u) || count > SIZE_MAX / 4u) return KUDA_ERROR_INVALID_VALUE;
    uint32_t *p = (uint32_t *)host_ptr(c, dst, count * 4u); if (!p) return KUDA_ERROR_INVALID_VALUE;
    for (size_t i = 0; i < count; i++) p[i] = v;
    return KUDA_SUCCESS;
}

/* ---------------------------------------------------------------- launch */
static uint32_t read32(const void *base, uint32_t off) { uint32_t v; memcpy(&v, (const uint8_t *)base + off, 4); return v; }

static CUresult vk_launch(CUcontext ctx, CUfunction f, const struct kuda_launch_cfg *cfg)
{
    struct vk_ctx *c = ctx->be_priv;
    if (f->be_id < 0) f->be_id = (int)(f->kernel - f->mod->kernels);
    unsigned idx = (unsigned)f->be_id;
    struct vk_mod *vm = f->mod->be_priv;
    if (!vm || idx >= vm->count) return KUDA_ERROR_INVALID_HANDLE;
    const struct kvk_record *r = (const struct kvk_record *)(f->mod->image_copy + sizeof(struct kvk_header)) + idx;
    if (cfg->smem > r->shared_size) return KUDA_ERROR_NOT_SUPPORTED;

    uint64_t g[3] = { (uint64_t)cfg->grid[0] * cfg->block[0], (uint64_t)cfg->grid[1] * cfg->block[1], (uint64_t)cfg->grid[2] * cfg->block[2] };
    if (g[0] > UINT32_MAX || g[1] > UINT32_MAX || g[2] > UINT32_MAX) return KUDA_ERROR_LAUNCH_OUT_OF_RESOURCES;
    uint32_t groups[3];
    for (int i = 0; i < 3; i++) groups[i] = (uint32_t)((g[i] + r->local_size[i] - 1) / r->local_size[i]);
    if (r->rows_per_group) {
        uint64_t need = 0;
        for (unsigned p = 0; p < r->nparams; p++) {
            if (!(r->params[p].flags & KVK_PARAM_ROWS)) continue;
            uint32_t rows = read32(cfg->params, r->params[p].offset);
            if (rows > (uint32_t)INT32_MAX) return KUDA_ERROR_INVALID_VALUE;
            need += (rows + r->rows_per_group - 1u) / r->rows_per_group;
        }
        groups[0] = need ? (uint32_t)need : 1u; groups[1] = groups[2] = 1;
    }
    /* push block: pointer i at 8*i, scalars at their recorded offsets, optional null mask */
    uint8_t push[128];
    memset(push, 0, sizeof push);
    uint32_t null_mask = 0;
    for (unsigned i = 0; i < r->pointer_count; i++) {
        uint64_t ptr;
        memcpy(&ptr, (const uint8_t *)cfg->params + r->params[r->pointer_ordinals[i]].offset, 8);
        if (!ptr) {
            if (r->null_mask_off == KVK_NO_NULLMASK) return KUDA_ERROR_INVALID_VALUE;
            null_mask |= 1u << i; ptr = c->dummy.addr;
        } else if (!G.nocheck && find_idx(c, ptr, 1) < 0) {
            fprintf(stderr, "kuda-vk: %s: pointer param %u (%#llx) is not inside any allocation\n", r->name, i, (unsigned long long)ptr);
            return KUDA_ERROR_INVALID_VALUE;
        }
        memcpy(push + 8u * i, &ptr, 8);
    }
    for (unsigned i = 0; i < r->scalar_count; i++) {
        uint32_t v = read32(cfg->params, r->params[r->scalars[i].ordinal].offset);
        memcpy(push + r->scalars[i].push_off, &v, 4);
    }
    if (r->null_mask_off != KVK_NO_NULLMASK) memcpy(push + r->null_mask_off, &null_mask, 4);

    if (!c->recording) {
        VkCommandBufferBeginInfo bi = { VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, 0, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT };
        VK_OK(vkBeginCommandBuffer(c->cb, &bi));
        c->recording = 1;
        if (G.prof) { vkCmdResetQueryPool(c->cb, c->qp, 0, 2 * MAX_BATCH); c->nq = 0; }
    }
    if (c->bound != vm->pipe[idx]) { vkCmdBindPipeline(c->cb, VK_PIPELINE_BIND_POINT_COMPUTE, vm->pipe[idx]); c->bound = vm->pipe[idx]; }
    if (r->push_bytes) vkCmdPushConstants(c->cb, vm->pl[idx], VK_SHADER_STAGE_COMPUTE_BIT, 0, r->push_bytes, push);
    if (G.prof) vkCmdWriteTimestamp(c->cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, c->qp, c->nq++);
    vkCmdDispatch(c->cb, groups[0], groups[1], groups[2]);
    if (G.prof) vkCmdWriteTimestamp(c->cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, c->qp, c->nq++);
    VkMemoryBarrier mb = { VK_STRUCTURE_TYPE_MEMORY_BARRIER, 0, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT };
    vkCmdPipelineBarrier(c->cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0, 0, 0, 0);
    c->pending_g[c->npending] = groups[0];
    c->pending_s[c->npending] = r->scalar_count ? read32(push, r->scalars[r->scalar_count - 1].push_off) : 0;
    c->pending_names[c->npending++] = f->kernel->name;
    if (G.sync_each || c->npending >= MAX_BATCH) {
        CUresult fr = flush(c);
        if (fr) fprintf(stderr, "kuda-vk: launch %s groups=%u,%u,%u local=%u\n", r->name, groups[0], groups[1], groups[2],
                        r->local_size[0] * r->local_size[1] * r->local_size[2]);
        return fr;
    }
    return KUDA_SUCCESS;
}

/* streams/events: one in-order queue; every sync point is a full flush (as in the Q8B BSP) */
static CUresult vk_stream_nop(CUstream s) { (void)s; return KUDA_SUCCESS; }
static CUresult vk_stream_sync(CUcontext c, CUstream s) { (void)s; return flush(c->be_priv); }
static CUresult vk_stream_wait(CUcontext c, CUstream s, CUevent e, unsigned f) { (void)s; (void)e; (void)f; return flush(c->be_priv); }
static CUresult vk_event_create(CUevent e) { e->be_priv = NULL; return KUDA_SUCCESS; }
static CUresult vk_event_destroy(CUevent e) { free(e->be_priv); e->be_priv = NULL; return KUDA_SUCCESS; }
static CUresult vk_event_record(CUevent e, CUstream s)
{
    (void)s;
    struct timespec *ts = e->be_priv;
    if (!ts) { ts = malloc(sizeof *ts); if (!ts) return KUDA_ERROR_OUT_OF_MEMORY; e->be_priv = ts; }
    return clock_gettime(CLOCK_MONOTONIC, ts) == 0 ? KUDA_SUCCESS : KUDA_ERROR_UNKNOWN;
}
static CUresult vk_event_nop(CUevent e) { (void)e; return KUDA_SUCCESS; }
static CUresult vk_event_sync(CUevent e) { return flush(e->ctx->be_priv); }
static CUresult vk_event_elapsed(CUevent a, CUevent b, float *ms)
{
    const struct timespec *x = a->be_priv, *y = b->be_priv;
    if (!x || !y) return KUDA_ERROR_INVALID_HANDLE;
    *ms = (float)((double)(y->tv_sec - x->tv_sec) * 1e3 + (double)(y->tv_nsec - x->tv_nsec) * 1e-6);
    return KUDA_SUCCESS;
}

static const struct kuda_backend vk_backend = {
    .name = "vulkan",
    .probe = vk_probe, .device_name = vk_device_name, .device_attr = vk_device_attr, .device_total_mem = vk_device_total_mem,
    .ctx_create = vk_ctx_create, .ctx_destroy = vk_ctx_destroy, .ctx_sync = vk_ctx_sync,
    .module_load_image = vk_module_load_image, .module_load = vk_module_load, .module_unload = vk_module_unload,
    .mem_alloc = vk_mem_alloc, .mem_free = vk_mem_free, .mem_info = vk_mem_info,
    .memcpy_h2d = vk_h2d, .memcpy_d2h = vk_d2h, .memcpy_d2d = vk_d2d, .memset_d8 = vk_set8, .memset_d32 = vk_set32,
    .launch = vk_launch,
    .stream_create = vk_stream_nop, .stream_destroy = vk_stream_nop, .stream_sync = vk_stream_sync, .stream_query = vk_stream_sync,
    .stream_wait_event = vk_stream_wait,
    .event_create = vk_event_create, .event_destroy = vk_event_destroy, .event_record = vk_event_record,
    .event_sync = vk_event_sync, .event_query = vk_event_nop, .event_elapsed = vk_event_elapsed,
};

const struct kuda_backend *kuda_backend_bsp(void) { return &vk_backend; }
