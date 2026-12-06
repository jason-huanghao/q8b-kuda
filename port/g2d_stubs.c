/* Linux stubs for the EwokOS g2d/klog symbols referenced by the Q8B BSP (backend.c/image.c).
   probe() sees g2d_get_version != OK so the core falls back to the CPU sim backend; image.c's parse-only path never calls the rest. */
#include <stdint.h>
#include <stdarg.h>
#include <stdlib.h>
#include <g2dclient/g2dclient.h>
int g2d_get_version(uint32_t *v){ (void)v; return -1; }
int g2d_get_clock(uint32_t *v){ (void)v; return -1; }
int g2d_shm_alloc_phy(uint32_t b,int*id,uint32_t**va,ewokos_addr_t*phy){ (void)b;(void)id;(void)va;(void)phy; return -1; }
void g2d_shm_free(uint32_t*p){ (void)p; }
int g2d_cl_program(const g2d_cl_program_req_t*r){ (void)r; return -1; }
int g2d_cl_program_free(const g2d_cl_program_free_req_t*r){ (void)r; return -1; }
int g2d_cl_dispatch(const g2d_cl_dispatch_req_t*r){ (void)r; return -1; }
int g2d_cl_dispatch_deferred(const g2d_cl_dispatch_req_t*r){ (void)r; return -1; }
int g2d_cl_dispatch_batch(const g2d_cl_batch_entry_t*e,uint32_t n,int f){ (void)e;(void)n;(void)f; return -1; }
int g2d_cl_finish(void){ return -1; }
void klog(const char*fmt,...){ (void)fmt; }
