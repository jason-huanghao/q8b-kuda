/* q8gemv_test: synthetic Q8_0 GEMV check + timing through the KUDA Vulkan backend.
 * usage: q8gemv_test IMAGE.q8b ROWS K [ITERS] [KERNEL]   (K % 256 == 0)
 * Random int8 weights / fp16 scales, random x; reference in double on the CPU.
 * env NV=n BASE=kernel1: KERNEL takes n vectors; every vector must be bit-identical to the 1-vector kernel BASE on the same x. */
#include <kuda.h>
#include "q8_0_repack.h"
#include "q6_0p.h"
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#define CHECK(c) do{ CUresult r_=(c); if(r_){ const char*s_=0; kuGetErrorString(r_,&s_); fprintf(stderr,"%s:%d %s (%d)\n",__FILE__,__LINE__,s_?s_:"err",r_); return 1; } }while(0)
static uint32_t rs = 12345; static uint32_t rnd(void){ rs ^= rs << 13; rs ^= rs >> 17; rs ^= rs << 5; return rs; }
static float h2f(uint16_t h){ uint32_t s=(h>>15)&1,e=(h>>10)&31,m=h&1023; float f; if(!e) f=ldexpf((float)m,-24); else if(e==31) f=INFINITY; else f=ldexpf((float)(m|1024),(int)e-25); return s?-f:f; }
static uint16_t f2h(float f){ /* round-to-nearest for small positive normal values used here */ int e; float m=frexpf(f,&e); int he=e-1+15; uint32_t mant=(uint32_t)lrintf((fabsf(m)*2-1)*1024); if(mant==1024){mant=0;he++;} return (uint16_t)((f<0?0x8000:0)|(he<<10)|mant); }
int main(int argc,char**argv){
  if(argc<4) return 2; const char*img=argv[1]; unsigned rows=atoi(argv[2]),K=atoi(argv[3]); int iters=argc>4?atoi(argv[4]):200; const char*kn=argc>5?argv[5]:"q8_0_gemv";
  if(K%256) { fprintf(stderr,"K %% 256\n"); return 2; }
  size_t nb=K/32, rowb=nb*34, wbytes=(size_t)rows*rowb;
  uint8_t*w=malloc(wbytes); float*x=malloc((size_t)K*4), *y=malloc((size_t)rows*4); double*ref=malloc((size_t)rows*8);
  for(unsigned r=0;r<rows;r++) for(size_t b=0;b<nb;b++){ uint8_t*p=w+r*rowb+b*34; float d=0.002f+0.0001f*(rnd()%100); uint16_t h=f2h(d); memcpy(p,&h,2); for(int i=0;i<32;i++) p[2+i]=(uint8_t)(int8_t)((int)(rnd()%255)-127); }
  for(unsigned i=0;i<K;i++) x[i]=((int)(rnd()%2001)-1000)*0.001f;
  int q6=strstr(kn,"q6_0p")!=0; uint8_t*w6=0; size_t w6bytes=(size_t)rows*(K/256)*208;   /* 6-bit: requantize the synthetic Q8_0 rows (q6 = round(q8 / 4) clamped), reference from the 6-bit values */
  if(q6){ w6=malloc(w6bytes); for(unsigned r=0;r<rows;r++) for(size_t b=0;b<nb;b++){ uint8_t*p=w+r*rowb+b*34; int8_t qq[32]; for(int i=0;i<32;i++){ int v=(int)lrintf((int8_t)p[2+i]/4.0f); qq[i]=v<-32?-32:v>31?31:v; p[2+i]=(uint8_t)qq[i]; }
      uint16_t h; memcpy(&h,p,2); q6_0p_put_block(w6+((size_t)r*(K/256)+b/8)*208,(int)(b%8),h,qq); } }
  double maxref=0; for(unsigned r=0;r<rows;r++){ double acc=0; for(size_t b=0;b<nb;b++){ const uint8_t*p=w+r*rowb+b*34; uint16_t h; memcpy(&h,p,2); double d=h2f(h),t=0; for(int i=0;i<32;i++) t+=(double)(int8_t)p[2+i]*x[b*32+i]; acc+=d*t; } ref[r]=acc; if(fabs(acc)>maxref) maxref=fabs(acc); }
  CHECK(kuInit(0)); CUdevice dev; CHECK(kuDeviceGet(&dev,0)); CUcontext ctx; CHECK(kuCtxCreate(&ctx,0,dev)); CUmodule mod; CHECK(kuModuleLoad(&mod,img));
  CUfunction fn; CHECK(kuModuleGetFunction(&fn,mod,kn));
  CUdeviceptr dw,dx,dy; CHECK(kuMemAlloc(&dw,wbytes)); CHECK(kuMemAlloc(&dx,(size_t)K*4)); CHECK(kuMemAlloc(&dy,(size_t)rows*4));
  const uint8_t*wsrc=w; uint8_t*pk=0; if(strchr(kn,'p')&&strstr(kn,"q8_0p")){ pk=malloc(wbytes); q8_0_repack_units(pk,w,wbytes/272); wsrc=pk; } if(q6){ wsrc=w6; wbytes=w6bytes; } CHECK(kuMemcpyHtoD(dw,wsrc,wbytes)); CHECK(kuMemcpyHtoD(dx,x,(size_t)K*4));
  /* env ROT=n: time over n copies of the weights in turn (>= ~64 MB in all), so each launch reads DRAM as in the engine instead of the SoC system cache */
  int nrot=getenv("ROT")?atoi(getenv("ROT")):1; if(nrot<1) nrot=1; if(nrot>32) nrot=32; CUdeviceptr rot[32]; rot[0]=dw; for(int j=1;j<nrot;j++){ CHECK(kuMemAlloc(&rot[j],wbytes)); CHECK(kuMemcpyHtoD(rot[j],wsrc,wbytes)); } free(pk);
  int n=rows,k=K; void*args[]={&dw,&dx,&dy,&n,&k};
  CHECK(kuLaunchKernel(fn,(rows+31)/32,1,1,128,1,1,0,NULL,args,NULL)); CHECK(kuCtxSynchronize()); /* grid is recomputed from rows_per_group by the backend */
  CHECK(kuMemcpyDtoH(y,dy,(size_t)rows*4));
  double maxerr=0; unsigned worst=0; for(unsigned r=0;r<rows;r++){ double e=fabs(y[r]-ref[r]); if(e>maxerr){maxerr=e;worst=r;} }
  printf("%s rows=%u K=%u: max|err|=%.3e (row %u, ref %.4f got %.4f) relative-to-max|y| %.2e -> %s\n",kn,rows,K,maxerr,worst,ref[worst],y[worst],maxerr/maxref,maxerr/maxref<1e-5?"PASS":"FAIL");
  /* env ALT=kernel: launch that kernel (same 5-arg ABI, same weights) between the timed launches, as the engine switches pipelines */
  CUfunction fa=0; if(getenv("ALT")) CHECK(kuModuleGetFunction(&fa,mod,getenv("ALT")));
  for(int i=0;i<iters;i++){ dw=rot[i%nrot]; CHECK(kuLaunchKernel(fn,(rows+31)/32,1,1,128,1,1,0,NULL,args,NULL)); if(fa) CHECK(kuLaunchKernel(fa,(rows+31)/32,1,1,128,1,1,0,NULL,args,NULL)); } dw=rot[0];
  CHECK(kuCtxSynchronize());
  if(getenv("NV")&&maxerr/maxref<1e-5){ int nv=atoi(getenv("NV")); CUfunction f1; CHECK(kuModuleGetFunction(&f1,mod,getenv("BASE")));
    float*xv=malloc((size_t)nv*K*4),*yv=malloc((size_t)nv*rows*4); for(size_t i=0;i<(size_t)nv*K;i++) xv[i]=i<K?x[i]:((int)(rnd()%2001)-1000)*0.001f;
    CHECK(kuMemFree(dx)); CHECK(kuMemFree(dy)); CHECK(kuMemAlloc(&dx,(size_t)nv*K*4)); CHECK(kuMemAlloc(&dy,(size_t)nv*rows*4)); CHECK(kuMemcpyHtoD(dx,xv,(size_t)nv*K*4));
    CHECK(kuLaunchKernel(fn,(rows+31)/32,1,1,128,1,1,0,NULL,args,NULL)); CHECK(kuCtxSynchronize()); CHECK(kuMemcpyDtoH(yv,dy,(size_t)nv*rows*4));
    size_t bad=0; for(int v=0;v<nv;v++){ CUdeviceptr x1=dx+(size_t)v*K*4,y1; CHECK(kuMemAlloc(&y1,(size_t)rows*4)); void*a1[]={&dw,&x1,&y1,&n,&k}; CHECK(kuLaunchKernel(f1,(rows+31)/32,1,1,128,1,1,0,NULL,a1,NULL)); CHECK(kuCtxSynchronize()); CHECK(kuMemcpyDtoH(y,y1,(size_t)rows*4));
      for(unsigned r=0;r<rows;r++) bad+=memcmp(&y[r],&yv[(size_t)v*rows+r],4)!=0; CHECK(kuMemFree(y1)); }
    printf("%d vectors vs %s: %zu of %zu outputs differ in bits -> %s\n",nv,getenv("BASE"),bad,(size_t)nv*rows,bad?"DIFFERENT":"IDENTICAL"); }
  printf("bytes per launch %.2f MB\n",(double)wbytes/1e6);
  CHECK(kuCtxDestroy(ctx)); return maxerr/maxref<1e-5?0:1; }
