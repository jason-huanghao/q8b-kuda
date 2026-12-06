/* q6kmoe_test: expert-indexed Q6_K GEMV (q6k_moe_gemv, unit-planar repack) vs a double-precision CPU reference on the ORIGINAL GGML layout.
 * usage: q6kmoe_test IMAGE.q8b RPE K NEXPERTS NSLOTS XSHARED [ITERS] [R TH] */
#include <kuda.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "q6k_repack.h"
#define CHECK(c) do{ CUresult r_=(c); if(r_){ const char*s_=0; kuGetErrorString(r_,&s_); fprintf(stderr,"%s:%d %s (%d)\n",__FILE__,__LINE__,s_?s_:"err",r_); return 1; } }while(0)
static uint32_t rs = 123456789; static uint32_t rnd(void){ rs ^= rs << 13; rs ^= rs >> 17; rs ^= rs << 5; return rs; }
static float h2f(uint16_t h){ uint32_t s=(h>>15)&1,e=(h>>10)&31,m=h&1023; float f; if(!e) f=ldexpf((float)m,-24); else f=ldexpf((float)(m|1024),(int)e-25); return s?-f:f; }
static uint16_t f2h(float f){ int e; float m=frexpf(f,&e); int he=e-1+15; uint32_t mant=(uint32_t)lrintf((fabsf(m)*2-1)*1024); if(mant==1024){mant=0;he++;} return (uint16_t)((f<0?0x8000:0)|(he<<10)|mant); }
int main(int argc,char**argv){
  if(argc<7) return 2; unsigned rpe=atoi(argv[2]),K=atoi(argv[3]),E=atoi(argv[4]),ns=atoi(argv[5]); int xshared=atoi(argv[6]); int iters=argc>7?atoi(argv[7]):200; int R=argc>8?atoi(argv[8]):4, TH=argc>9?atoi(argv[9]):128;
  if(R<1||TH%16||rpe%R||K%256||((size_t)rpe*(K/256)*E)%8||ns>16){ fprintf(stderr,"invalid config: need rpe%%R==0, TH%%16==0, K%%256==0, total blocks %%8==0 (invalid configs hang the GPU)\n"); return 2; }
  size_t nb=K/256, rowb=nb*210, ebytes=(size_t)rpe*rowb, wbytes=ebytes*E;
  uint8_t*w=malloc(wbytes); for(size_t i=0;i<wbytes;i++) w[i]=(uint8_t)rnd();
  for(size_t b=0;b<wbytes/210;b++){ uint8_t*p=w+b*210; for(int i=0;i<16;i++) p[192+i]=(uint8_t)((int)(rnd()%64)-32); uint16_t d=f2h(0.0003f+0.00001f*(rnd()%100)); memcpy(p+208,&d,2); }
  int ids[16]; for(unsigned s=0;s<ns;s++) ids[s]=(int)(rnd()%E);
  size_t xn=xshared?K:(size_t)K*ns; float*x=malloc(xn*4); for(size_t i=0;i<xn;i++) x[i]=((int)(rnd()%2001)-1000)*0.001f;
  size_t nout=(size_t)ns*rpe; float*y=calloc(nout,4); double*ref=malloc(nout*8); double maxref=0;
  for(unsigned s=0;s<ns;s++) for(unsigned r=0;r<rpe;r++){ double acc=0; const float*xs=x+(xshared?0:(size_t)s*K);
    for(size_t b=0;b<nb;b++){ const uint8_t*p=w+(size_t)ids[s]*ebytes+(size_t)r*rowb+b*210; uint16_t hd; memcpy(&hd,p+208,2); double d=h2f(hd); const uint8_t*ql=p,*qh=p+128; const int8_t*sc=(const int8_t*)(p+192);
      for(int n=0;n<2;n++){ const uint8_t*q=ql+64*n,*h=qh+32*n; const int8_t*c=sc+8*n; const float*xx=xs+b*256+128*n;
        for(int l=0;l<32;l++){ int is=l/16;
          int q1=((q[l]&15)|(((h[l]>>0)&3)<<4))-32, q2=((q[l+32]&15)|(((h[l]>>2)&3)<<4))-32, q3=((q[l]>>4)|(((h[l]>>4)&3)<<4))-32, q4=((q[l+32]>>4)|(((h[l]>>6)&3)<<4))-32;
          acc+=d*c[is]*q1*xx[l]; acc+=d*c[is+2]*q2*xx[l+32]; acc+=d*c[is+4]*q3*xx[l+64]; acc+=d*c[is+6]*q4*xx[l+96]; } } }
    ref[(size_t)s*rpe+r]=acc; if(fabs(acc)>maxref) maxref=fabs(acc); }
  uint8_t*wr=malloc(wbytes); q6k_repack_units(wr,w,wbytes/1680);
  CHECK(kuInit(0)); CUdevice dev; CHECK(kuDeviceGet(&dev,0)); CUcontext ctx; CHECK(kuCtxCreate(&ctx,0,dev)); CUmodule mod; CHECK(kuModuleLoad(&mod,argv[1]));
  CUfunction fn; CHECK(kuModuleGetFunction(&fn,mod,"q6k_moe_gemv"));
  CUdeviceptr dw,di,dx,dy; CHECK(kuMemAlloc(&dw,wbytes)); CHECK(kuMemAlloc(&di,64)); CHECK(kuMemAlloc(&dx,xn*4)); CHECK(kuMemAlloc(&dy,nout*4));
  CHECK(kuMemcpyHtoD(dw,wr,wbytes)); CHECK(kuMemcpyHtoD(di,ids,ns*4)); CHECK(kuMemcpyHtoD(dx,x,xn*4));
  int p_rpe=rpe,p_K=K,p_es=(int)(rpe*nb),p_xs=xshared?0:(int)K,p_ns=ns,p_unused=0; void*args[]={&dw,&di,&dx,&dy,&p_rpe,&p_K,&p_es,&p_xs,&p_ns,&p_unused};
  unsigned rpw=TH/16*R, groups=(ns*rpe+rpw-1)/rpw;
  CHECK(kuLaunchKernel(fn,groups,1,1,TH,1,1,0,NULL,args,NULL)); CHECK(kuCtxSynchronize()); CHECK(kuMemcpyDtoH(y,dy,nout*4));
  double maxerr=0; size_t worst=0; for(size_t i=0;i<nout;i++){ double e=fabs(y[i]-ref[i]); if(e>maxerr){maxerr=e;worst=i;} }
  printf("q6k_moe_gemv rpe=%u K=%u E=%u slots=%u xshared=%d R=%d TH=%d: max|err|=%.3e (idx %zu ref %.4f got %.4f) rel %.2e -> %s\n",rpe,K,E,ns,xshared,R,TH,maxerr,worst,ref[worst],y[worst],maxerr/maxref,maxerr/maxref<2e-5?"PASS":"FAIL");
  for(int i=0;i<iters;i++) CHECK(kuLaunchKernel(fn,groups,1,1,TH,1,1,0,NULL,args,NULL)); CHECK(kuCtxSynchronize());
  printf("bytes read per launch %.2f MB (selected experts)\n",(double)ns*rpe*rowb/1e6);
  CHECK(kuCtxDestroy(ctx)); return maxerr/maxref<2e-5?0:1; }
