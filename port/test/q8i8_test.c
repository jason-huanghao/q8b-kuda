/* q8i8_test: int8-dot multi-token Q8_0 GEMM (q8_quant + q8_0p_gemm_i8) correctness + cold timing.
 * usage: q8i8_test IMAGE.q8b ROWS K NT [COPIES] [ITERS] [ROWS_PER_WG]  -- weights random, fp64 reference.
 * env Q6=1: 6-bit weights (q6_0p, port/q6_0p.h; requantized q = round(q8 / 4)), kernels q6_0p_gemm_i8 / q6_0p_gemv. */
#include <kuda.h>
#include "q8_0_repack.h"
#include "q6_0p.h"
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
  if(argc<5) return 2; unsigned rows=atoi(argv[2]),K=atoi(argv[3]),NT=atoi(argv[4]); int copies=argc>5?atoi(argv[5]):16, iters=argc>6?atoi(argv[6]):64, rpw=argc>7?atoi(argv[7]):32, TH=argc>8?atoi(argv[8]):128;
  size_t nb=K/32, rowb=nb*34, wbytes=(size_t)rows*rowb;
  uint8_t*w=malloc(wbytes), *pk=malloc(wbytes); float*x=malloc((size_t)NT*K*4), *y=malloc((size_t)NT*rows*4); double*ref=malloc((size_t)NT*rows*8);
  for(unsigned r=0;r<rows;r++) for(size_t b=0;b<nb;b++){ uint8_t*p=w+r*rowb+b*34; float d=0.002f+0.0001f*(rnd()%100); uint16_t h=f2h(d); memcpy(p,&h,2); for(int i=0;i<32;i++) p[2+i]=(uint8_t)(int8_t)((int)(rnd()%255)-127); }
  int q6=getenv("Q6")&&atoi(getenv("Q6"));
  if(q6) for(unsigned r=0;r<rows;r++) for(size_t b=0;b<nb;b++){ uint8_t*p=w+r*rowb+b*34; for(int i=0;i<32;i++){ int v=(int)lrintf((int8_t)p[2+i]/4.0f); p[2+i]=(uint8_t)(int8_t)(v<-32?-32:v>31?31:v); } }
  for(size_t i=0;i<(size_t)NT*K;i++) x[i]=((int)(rnd()%2001)-1000)*0.001f;
  double maxref=0; for(unsigned t=0;t<NT;t++) for(unsigned r=0;r<rows;r++){ double acc=0; for(size_t b=0;b<nb;b++){ const uint8_t*p=w+r*rowb+b*34; uint16_t h; memcpy(&h,p,2); double d=h2f(h),s=0; for(int i=0;i<32;i++) s+=(double)(int8_t)p[2+i]*x[(size_t)t*K+b*32+i]; acc+=d*s; } ref[(size_t)t*rows+r]=acc; if(fabs(acc)>maxref) maxref=fabs(acc); }
  /* reference with the same activation quantization as q8_quant.comp */
  double *refq=malloc((size_t)NT*rows*8); double maxrefq=0;
  float *xq=malloc((size_t)NT*K*4);
  for(unsigned t=0;t<NT;t++) for(size_t b=0;b<nb;b++){ float amax=0; for(int i=0;i<32;i++){ float a=fabsf(x[(size_t)t*K+b*32+i]); if(a>amax) amax=a; } float d=amax/127.0f, id=d>0?1.0f/d:0.0f; for(int i=0;i<32;i++){ float s=x[(size_t)t*K+b*32+i]*id; float q=(s>0?1.0f:s<0?-1.0f:0.0f)*floorf(fabsf(s)+0.5f); xq[(size_t)t*K+b*32+i]=q*d; } }
  for(unsigned t=0;t<NT;t++) for(unsigned r=0;r<rows;r++){ double acc=0; for(size_t b=0;b<nb;b++){ const uint8_t*p=w+r*rowb+b*34; uint16_t h; memcpy(&h,p,2); double d=h2f(h),s=0; for(int i=0;i<32;i++) s+=(double)(int8_t)p[2+i]*xq[(size_t)t*K+b*32+i]; acc+=d*s; } refq[(size_t)t*rows+r]=acc; if(fabs(acc)>maxrefq) maxrefq=fabs(acc); }
  if(q6){ size_t w6=(size_t)rows*(K/256)*208; for(unsigned r=0;r<rows;r++) for(size_t b=0;b<nb;b++){ const uint8_t*p=w+r*rowb+b*34; uint16_t h; memcpy(&h,p,2); q6_0p_put_block(pk+((size_t)r*(K/256)+b/8)*208,(int)(b%8),h,(const int8_t*)p+2); } wbytes=w6; }
  else q8_0_repack_units(pk,w,wbytes/272);
  CHECK(kuInit(0)); CUdevice dev; CHECK(kuDeviceGet(&dev,0)); CUcontext ctx; CHECK(kuCtxCreate(&ctx,0,dev)); CUmodule mod; CHECK(kuModuleLoad(&mod,argv[1]));
  CUfunction fn, f1, fq; CHECK(kuModuleGetFunction(&fn,mod,q6?"q6_0p_gemm_i8":"q8_0p_gemm_i8")); CHECK(kuModuleGetFunction(&fq,mod,"q8_quant")); CHECK(kuModuleGetFunction(&f1,mod,q6?"q6_0p_gemv":"q8_0p_gemv"));
  CUdeviceptr dw[64],dx,dy,dp; if(copies>64) copies=64; for(int c=0;c<copies;c++){ CHECK(kuMemAlloc(&dw[c],wbytes)); CHECK(kuMemcpyHtoD(dw[c],pk,wbytes)); }
  CUdeviceptr dq; size_t qs=(size_t)(K/256)*88; CHECK(kuMemAlloc(&dx,(size_t)NT*K*4)); CHECK(kuMemAlloc(&dq,(size_t)NT*qs*4+64)); CHECK(kuMemAlloc(&dy,(size_t)NT*rows*4)); CHECK(kuMemAlloc(&dp,64)); CHECK(kuMemcpyHtoD(dx,x,(size_t)NT*K*4));
  int n=rows,k=K,nt=NT,ldx=(int)qs,ldy=rows,z=0,kk0=K,ldxf=K; float zf=0; unsigned qgrid=(NT*(K/32)+63)/64; int qsi=(int)qs; void*qa[]={&dx,&dq,&dp,&dp,&kk0,&nt,&ldxf,&qsi,&z,&zf};
  unsigned grid=(rows+rpw-1)/rpw;
  CHECK(kuLaunchKernel(fq,qgrid,1,1,64,1,1,0,NULL,qa,NULL)); { void*a[]={&dw[0],&dq,&dy,&dp,&n,&k,&nt,&ldx,&ldy,&zf}; CHECK(kuLaunchKernel(fn,grid,1,1,TH,1,1,0,NULL,a,NULL)); }
  CHECK(kuCtxSynchronize()); CHECK(kuMemcpyDtoH(y,dy,(size_t)NT*rows*4));
  double maxerr=0, maxdev=0; for(size_t i=0;i<(size_t)NT*rows;i++){ double e=fabs(y[i]-refq[i]); if(e>maxerr) maxerr=e; double e2=fabs(y[i]-ref[i]); if(e2>maxdev) maxdev=e2; }
  printf("%s rows=%u K=%u NT=%u: max|err| vs same-quantization ref %.3e (max|y| %.3f) -> %s; deviation from fp32-activation ref %.3e (%.2e of max)\n",q6?"q6_0p_gemm_i8":"q8_0p_gemm_i8",rows,K,NT,maxerr,maxref,maxerr/maxref<1e-3?"PASS":"FAIL",maxdev,maxdev/maxref);
  for(int rep=0;rep<2;rep++){ double w0=now(); while(now()-w0<0.4){ for(int i=0;i<32;i++){ void*a[]={&dw[i%copies],&dq,&dy,&dp,&n,&k,&nt,&ldx,&ldy,&zf}; CHECK(kuLaunchKernel(fn,grid,1,1,TH,1,1,0,NULL,a,NULL)); } CHECK(kuCtxSynchronize()); } }  /* warm the GPU clock (ondemand devfreq) */
  double t0=now(); for(int i=0;i<iters;i++){ void*a[]={&dw[i%copies],&dq,&dy,&dp,&n,&k,&nt,&ldx,&ldy,&zf}; CHECK(kuLaunchKernel(fn,grid,1,1,TH,1,1,0,NULL,a,NULL)); } CHECK(kuCtxSynchronize()); double tg=(now()-t0)/iters;
  printf("gemm NT=%u: %.1f us/launch (%.2f MB weights -> %.1f GB/s, %.1f GFLOP/s)\n",NT,tg*1e6,wbytes/1e6,wbytes/tg/1e9,2.0*rows*K*NT/tg/1e9);
  { void*a[]={&dw[0],&dx,&dy,&n,&k}; CHECK(kuLaunchKernel(f1,(rows+31)/32,1,1,128,1,1,0,NULL,a,NULL)); } CHECK(kuCtxSynchronize());
  { double w0=now(); while(now()-w0<0.4){ for(int i=0;i<32;i++){ void*a[]={&dw[i%copies],&dx,&dy,&n,&k}; CHECK(kuLaunchKernel(f1,(rows+31)/32,1,1,128,1,1,0,NULL,a,NULL)); } CHECK(kuCtxSynchronize()); } }
  t0=now(); for(int i=0;i<iters;i++){ void*a[]={&dw[i%copies],&dx,&dy,&n,&k}; CHECK(kuLaunchKernel(f1,(rows+31)/32,1,1,128,1,1,0,NULL,a,NULL)); } CHECK(kuCtxSynchronize()); double t1=(now()-t0)/iters;
  printf("gemv (1 token) : %.1f us/launch (%.1f GB/s); gemm/gemv time ratio %.2f for %u tokens\n",t1*1e6,wbytes/t1/1e9,tg/t1,NT);
  (void)z; CHECK(kuCtxDestroy(ctx)); return 0; }
