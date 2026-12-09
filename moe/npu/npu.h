/* q8b-kuda NPU host library (Hexagon V68 CDSP through FastRPC, unsigned PD).  Step N1 of moe/PLAN.md.
 * The DSP library is libq8bnpu_skel.so (moe/npu/dsp); it is found through ADSP_LIBRARY_PATH. */
#pragma once
#include <stddef.h>
#include <stdint.h>
#include "q8bnpu.h"

int npu_open(int burst);                 /* 0 = ok; opens the session and votes power */
void npu_close(void);
remote_handle64 npu_handle(void);
/* map a dma-buf (host mapping host, size bytes) into the DSP: fastrpc_mmap on the host, then HAP_mmap on the DSP */
int npu_map(int fd, void *host, size_t size, uint32_t *va, double *host_ms, double *dsp_ms);
int npu_unmap(int fd, void *host, size_t size, uint32_t va, double *ms);
/* the checksum q8bnpu_readbw returns for n bytes (n % 128 == 0) read iters times */
uint64 npu_ref_sum(const void *p, size_t n, uint32_t iters);
