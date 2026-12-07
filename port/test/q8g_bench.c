/* q8g_bench: prefill-shape timing + check of the multi-token Q8_0 int8 GEMM in an image (q8_quant + q8_0p_gemm_i8), launched as the engine does
 * with GEMM_SWAP (grid x = token tiles of TT, y = row tiles of RT, TH threads, p9 = 1).
 * usage: q8g_bench IMAGE ROWS K NT ITERS RT TT TH [OUT.f32 [CMP.f32]]
 *   checks the first 64 rows x all NT tokens against a host reference with the same activation quantization (PASS if max|err| < 1e-3 max|y|);
 *   OUT.f32: write the whole output; CMP.f32: compare the whole output with another run's (max|d|, count of differing floats). */
#include <kuda.h>
#include "q8_0_repack.h"
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#define CHECK(c) do{ CUresult r_=(c); if(r_){ const char*s_=0; kuGetErrorString(r_,&s_); fprintf(stderr,"%s:%d %s (%d)\n",__FILE__,__LINE__,s_?s_:"err",r_); return 1; } }while(0)
static uint32_t rs = 777; static uint32_t rnd(void){ rs ^= rs << 13; rs ^= rs >> 17; rs ^= rs << 5; return rs; }
static float h2f(uint16_t h){ uint32_t s=(h>>15)&1,e=(h>>10)&31,m=h&1023; float f; if(!e) f=ldexpf((float)m,-24); else f=ldexpf((float)(m|1024),(int)e-25); return s?-f:f; }
static uint16_t f2h(float f){ int e; float m=frexpf(f,&e); int he=e-1+15; uint32_t mant=(uint32_t)lrintf((fabsf(m)*2-1)*1024); if(mant==1024){mant=0;he++;} return (uint16_t)((f<0?0x8000:0)|(he<<10)|mant); }
static double now(void){ struct timespec t; clock_gettime(CLOCK_MONOTONIC,&t); return t.tv_sec+t.tv_nsec*1e-9; }
int main(int argc,char**argv){
  if(argc<9){ fprintf(stderr,"usage: q8g_bench IMAGE ROWS K NT ITERS RT TT TH [OUT.f32 [CMP.f32]]\n"); return 2; }
  unsigned rows=atoi(argv[2]),K=atoi(argv[3]),NT=atoi(argv[4]); int iters=atoi(argv[5]),RT=atoi(argv[6]),TT=atoi(argv[7]),TH=atoi(argv[8]);
  size_t nb=K/32, rowb=nb*34, wbytes=(size_t)rows*rowb; unsigned RC=rows<64?rows:64;
  uint8_t*w=malloc(wbytes),*pk=malloc(wbytes); float*x=malloc((size_t)NT*K*4),*y=malloc((size_t)NT*rows*4),*xq=malloc((size_t)NT*K*4);
  for(unsigned r=0;r<rows;r++) for(size_t b=0;b<nb;b++){ uint8_t*p=w+r*rowb+b*34; float d=0.002f+0.0001f*(rnd()%100); uint16_t h=f2h(d); memcpy(p,&h,2); for(int i=0;i<32;i++) p[2+i]=(uint8_t)(int8_t)((int)(rnd()%255)-127); }
  for(size_t i=0;i<(size_t)NT*K;i++) x[i]=((int)(rnd()%2001)-1000)*0.001f;
  for(unsigned t=0;t<NT;t++) for(size_t b=0;b<nb;b++){ float amax=0; for(int i=0;i<32;i++){ float a=fabsf(x[(size_t)t*K+b*32+i]); if(a>amax) amax=a; } float d=amax/127.0f, id=d>0?1.0f/d:0.0f; for(int i=0;i<32;i++){ float s=x[(size_t)t*K+b*32+i]*id; float q=(s>0?1.0f:s<0?-1.0f:0.0f)*floorf(fabsf(s)+0.5f); xq[(size_t)t*K+b*32+i]=q*d; } }
  double*ref=malloc((size_t)NT*RC*8), maxref=0;
  for(unsigned t=0;t<NT;t++) for(unsigned r=0;r<RC;r++){ double acc=0; for(size_t b=0;b<nb;b++){ const uint8_t*p=w+r*rowb+b*34; uint16_t h; memcpy(&h,p,2); double d=h2f(h),s=0; for(int i=0;i<32;i++) s+=(double)(int8_t)p[2+i]*xq[(size_t)t*K+b*32+i]; acc+=d*s; } ref[(size_t)t*RC+r]=acc; if(fabs(acc)>maxref) maxref=fabs(acc); }
  q8_0_repack_units(pk,w,wbytes/272);
  CHECK(kuInit(0)); CUdevice dev; CHECK(kuDeviceGet(&dev,0)); CUcontext ctx; CHECK(kuCtxCreate(&ctx,0,dev)); CUmodule mod; CHECK(kuModuleLoad(&mod,argv[1]));
  CUfunction fn,fq; CHECK(kuModuleGetFunction(&fn,mod,"q8_0p_gemm_i8")); CHECK(kuModuleGetFunction(&fq,mod,"q8_quant"));
  enum{ NC=4 }; CUdeviceptr dw[NC],dx,dq,dy,dp; for(int c=0;c<NC;c++){ CHECK(kuMemAlloc(&dw[c],wbytes)); CHECK(kuMemcpyHtoD(dw[c],pk,wbytes)); }
  size_t qs=(size_t)(K/256)*88; CHECK(kuMemAlloc(&dx,(size_t)NT*K*4)); CHECK(kuMemAlloc(&dq,(size_t)NT*qs*4+256)); CHECK(kuMemAlloc(&dy,(size_t)NT*rows*4)); CHECK(kuMemAlloc(&dp,256)); CHECK(kuMemcpyHtoD(dx,x,(size_t)NT*K*4));
  int n=rows,k=K,nt=NT,ldx=(int)qs,ldy=rows,z=0,kk0=K,ldxf=K; float one=1.0f,zf=0; int qsi=(int)qs; void*qa[]={&dx,&dq,&dp,&dp,&kk0,&nt,&ldxf,&qsi,&z,&zf};
  unsigned gx=(NT+TT-1)/TT, gy=(rows+RT-1)/RT;
  CHECK(kuLaunchKernel(fq,(NT*(K/32)+63)/64,1,1,64,1,1,0,NULL,qa,NULL));
  { void*a[]={&dw[0],&dq,&dy,&dp,&n,&k,&nt,&ldx,&ldy,&one}; CHECK(kuLaunchKernel(fn,gx,gy,1,TH,1,1,0,NULL,a,NULL)); }
  CHECK(kuCtxSynchronize()); CHECK(kuMemcpyDtoH(y,dy,(size_t)NT*rows*4));
  double maxerr=0; for(unsigned t=0;t<NT;t++) for(unsigned r=0;r<RC;r++){ double e=fabs(y[(size_t)t*rows+r]-ref[(size_t)t*RC+r]); if(e>maxerr) maxerr=e; }
  printf("rows=%u K=%u NT=%u RT=%d TT=%d TH=%d: max|err| vs same-quantization ref (first %u rows) %.3e (max|y| %.3f) -> %s\n",rows,K,NT,RT,TT,TH,RC,maxerr,maxref,maxerr/maxref<1e-3?"PASS":"FAIL");
  if(argc>9){ FILE*f=fopen(argv[9],"wb"); fwrite(y,4,(size_t)NT*rows,f); fclose(f); }
  if(argc>10){ FILE*f=fopen(argv[10],"rb"); float*c=malloc((size_t)NT*rows*4); if(f&&fread(c,4,(size_t)NT*rows,f)==(size_t)NT*rows){ double md=0,my=0; size_t nd=0; for(size_t i=0;i<(size_t)NT*rows;i++){ double d=fabs(c[i]-y[i]); if(d>md) md=d; if(c[i]!=y[i]) nd++; if(fabs(c[i])>my) my=fabs(c[i]); }
      printf("vs %s: max|d| %.3e (%.2e of max|y|), %zu of %zu floats differ\n",argv[10],md,md/my,nd,(size_t)NT*rows); } else printf("cmp file unreadable\n"); if(f) fclose(f); }
  int MB; { double t0=now(); void*a[]={&dw[1],&dq,&dy,&dp,&n,&k,&nt,&ldx,&ldy,&one}; CHECK(kuLaunchKernel(fn,gx,gy,1,TH,1,1,0,NULL,a,NULL)); CHECK(kuCtxSynchronize()); double t1=now()-t0; MB=(int)(0.15/t1); if(MB<1) MB=1; if(MB>8) MB=8; if(t1>0.4){ printf("gemm: %.1f us/launch (single, too slow to repeat)\n",t1*1e6); CHECK(kuCtxDestroy(ctx)); return 0; } }   /* GPU time per submit < ~0.15 s (msm hangcheck) */
  for(int rep=0;rep<2;rep++){ double w0=now(); while(now()-w0<0.3){ for(int i=0;i<MB;i++){ void*a[]={&dw[i%NC],&dq,&dy,&dp,&n,&k,&nt,&ldx,&ldy,&one}; CHECK(kuLaunchKernel(fn,gx,gy,1,TH,1,1,0,NULL,a,NULL)); } CHECK(kuCtxSynchronize()); } }
  double tt=0; int done=0; while(done<iters){ int m=iters-done<MB?iters-done:MB; double t0=now(); for(int i=0;i<m;i++){ void*a[]={&dw[(done+i)%NC],&dq,&dy,&dp,&n,&k,&nt,&ldx,&ldy,&one}; CHECK(kuLaunchKernel(fn,gx,gy,1,TH,1,1,0,NULL,a,NULL)); } CHECK(kuCtxSynchronize()); tt+=now()-t0; done+=m; }
  double tg=tt/iters; printf("gemm: %.1f us/launch, %.1f GMAC/s (%.0f GOP/s)\n",tg*1e6,(double)rows*K*NT/tg/1e9,2.0*rows*K*NT/tg/1e9);
  CHECK(kuCtxDestroy(ctx)); return 0; }
