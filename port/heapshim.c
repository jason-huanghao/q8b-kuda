/* LD_PRELOAD shim: lets Turnip (Mesa's Vulkan driver for Adreno) offer a larger GPU heap.
 *
 * Turnip sizes its one memory heap as 3/4 of physical RAM, read with sysconf(_SC_PHYS_PAGES), and refuses allocations beyond it
 * ("Out of heap memory").  On the 32 GB Q8B that is 23.02 GiB, just short of the full model + MTP head + a 16k context.
 * With Q4E_GPU_HEAP_GB=G set, this shim answers _SC_PHYS_PAGES so that 3/4 of it is G GiB; every other query goes to libc.
 * Only the process it is preloaded into is affected; nothing on the system changes.  Real RAM is still watched by
 * scripts/memguard-run.sh (which reads /proc/meminfo, not sysconf).
 *
 * Guard rail: the heap is never raised above real RAM minus 5 GiB, and never lowered.
 *
 *   gcc -O2 -shared -fPIC -o build-llm-vk/heapshim.so port/heapshim.c -ldl
 *   Q4E_GPU_HEAP_GB=24 LD_PRELOAD=$PWD/build-llm-vk/heapshim.so vulkaninfo | grep -A1 'memoryHeaps\[0\]'
 */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>

long sysconf(int name) {
    static long (*real)(int);
    if (!real) real = (long (*)(int))dlsym(RTLD_NEXT, "sysconf");
    long v = real(name);
    if (name != _SC_PHYS_PAGES || v <= 0) return v;
    const char *e = getenv("Q4E_GPU_HEAP_GB");
    long page = real(_SC_PAGE_SIZE);
    if (!e || page <= 0) return v;
    double ram = (double)v * page, want = atof(e) * 1073741824.0, max = ram - 5.0 * 1073741824.0;
    if (want > max) want = max;
    if (want <= ram * 0.75) return v;
    static int told;
    if (!told) { told = 1; fprintf(stderr, "heapshim: GPU heap %.2f GiB (3/4 of RAM would be %.2f GiB)\n", want / 1073741824.0, ram * 0.75 / 1073741824.0); }
    return (long)(want / 0.75 / page);
}
