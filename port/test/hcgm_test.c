/* hcgm_test: hc_gate_mix (qwen4exp hyper-connection gate + stream mix) on synthetic data vs a double CPU reference, plus timing.
 * usage: hcgm_test IMAGE.q8b [ITERS] [OUT_PER_WG] [TH]   (launch E/OUT_PER_WG workgroups of TH threads; 4*HGM_R of hc_gate_mix.comp, i.e. 8 64)
 * Weights: Wup = 4E rows x 256 Q8_0 (unit-planar repack), li = 260 floats (silu(li*0.25) feeds the gate), xn = 4 x E floats. E = 2048. */
#include <kuda.h>
#include "q8_0_repack.h"
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#define CHECK(c) do{ CUresult r_=(c); if(r_){ const char*s_=0; kuGetErrorString(r_,&s_); fprintf(stderr,"%s:%d %s (%d)\n",__FILE__,__LINE__,s_?s_:"err",r_); return 1; } }while(0)
static uint32_t rs=4242; static uint32_t rnd(void){ rs^=rs<<13; rs^=rs>>17; rs^=rs<<5; return rs; }
static float h2f(uint16_t h){ uint32_t s=(h>>15)&1,e=(h>>10)&31,m=h&1023; float f; if(!e) f=ldexpf((float)m,-24); else f=ldexpf((float)(m|1024),(int)e-25); return s?-f:f; }
static uint16_t f2h(float f){ int e; float m=frexpf(f,&e); int he=e-1+15; uint32_t mant=(uint32_t)lrintf((fabsf(m)*2-1)*1024); if(mant==1024){mant=0;he++;} return (uint16_t)((f<0?0x8000:0)|(he<<10)|mant); }
int main(int argc,char**argv){
  if(argc<2){ fprintf(stderr,"usage: hcgm_test IMAGE [ITERS] [OUT_PER_WG] [TH]\n"); return 2; }
  int iters=argc>2?atoi(argv[2]):3000, opw=argc>3?atoi(argv[3]):8, th=argc>4?atoi(argv[4]):64; const int E=2048,HC=4,LR=256;
  size_t nrows=(size_t)HC*E, wbytes=nrows*LR/32*34; uint8_t*w=malloc(wbytes);
  for(size_t b=0;b<wbytes/34;b++){ uint8_t*p=w+b*34; uint16_t h=f2h(0.004f+0.0002f*(rnd()%100)); memcpy(p,&h,2); for(int j=0;j<32;j++) p[2+j]=(uint8_t)(int8_t)((int)(rnd()%255)-127); }
  float li[LR+HC+12]; for(int i=0;i<LR+HC+12;i++) li[i]=((int)(rnd()%2001)-1000)*0.004f;
  float*xn=malloc(HC*E*4); for(int i=0;i<HC*E;i++) xn[i]=((int)(rnd()%2001)-1000)*0.002f;
  double lo[LR]; for(int k=0;k<LR;k++){ double v=li[k]*0.25; lo[k]=v/(1+exp(-v)); }
  double*ref=malloc(E*8),mx=0; for(int i=0;i<E;i++){ double r=0; for(int s=0;s<HC;s++){ const uint8_t*row=w+((size_t)s*E+i)*(LR/32*34); double a=0;
      for(int b=0;b<LR/32;b++){ uint16_t h; memcpy(&h,row+b*34,2); double d=h2f(h),t=0; for(int j=0;j<32;j++) t+=(double)(int8_t)row[b*34+2+j]*lo[b*32+j]; a+=d*t; }
      r+=xn[s*E+i]/(1+exp(-a)); } ref[i]=r*0.25; if(fabs(ref[i])>mx) mx=fabs(ref[i]); }
  CHECK(kuInit(0)); CUdevice dev; CHECK(kuDeviceGet(&dev,0)); CUcontext ctx; CHECK(kuCtxCreate(&ctx,0,dev)); CUmodule mod; CHECK(kuModuleLoad(&mod,argv[1]));
  CUfunction fn; CHECK(kuModuleGetFunction(&fn,mod,"hc_gate_mix"));
  CUdeviceptr dw,dl,dx,dm; CHECK(kuMemAlloc(&dw,wbytes)); CHECK(kuMemAlloc(&dl,sizeof li)); CHECK(kuMemAlloc(&dx,HC*E*4)); CHECK(kuMemAlloc(&dm,E*4));
  uint8_t*pk=malloc(wbytes); q8_0_repack_units(pk,w,wbytes/272); CHECK(kuMemcpyHtoD(dw,pk,wbytes)); free(pk);
  CHECK(kuMemcpyHtoD(dl,li,sizeof li)); CHECK(kuMemcpyHtoD(dx,xn,HC*E*4));
  int e=E,z=0; float sc=1.0f/HC; void*a[]={&dw,&dl,&dx,&dm,&e,&z,&z,&z,&z,&sc}; unsigned G=E/opw;
  CHECK(kuLaunchKernel(fn,G,1,1,th,1,1,0,NULL,a,NULL)); CHECK(kuCtxSynchronize()); float*y=malloc(E*4); CHECK(kuMemcpyDtoH(y,dm,E*4));
  if(getenv("DUMP")){ FILE*f=fopen(getenv("DUMP"),"wb"); fwrite(y,4,E,f); fclose(f); }   /* raw output, for bitwise old-vs-new comparison */
  double me=0; int wi=0; for(int i=0;i<E;i++){ double d=fabs(y[i]-ref[i]); if(d>me){ me=d; wi=i; } }
  for(int i=0;i<iters;i++) CHECK(kuLaunchKernel(fn,G,1,1,th,1,1,0,NULL,a,NULL)); CHECK(kuCtxSynchronize());
  printf("bytes read per launch %.2f MB\n",(double)wbytes/1e6);
  printf("hc_gate_mix E=%d out/wg=%d th=%d: max|err| %.3e (i %d ref %.5f got %.5f) rel %.2e -> %s\n",E,opw,th,me,wi,ref[wi],y[wi],me/mx,me/mx<1e-5?"PASS":"FAIL");
  CHECK(kuCtxDestroy(ctx)); return me/mx<1e-5?0:1; }
