/* q8moe_test: expert-indexed Q8_0 GEMV (q8_0p_moe_gemv, gen_q8_0p_moe.py) on synthetic data vs a double CPU reference.
 * usage: q8moe_test IMAGE RPE K NEXP NSLOTS XSHARED FUSE [ITERS]
 *   XSHARED=1: one x for all slots (gate/up), 0: x per slot (down).  FUSE=1: a second matrix (up) at an offset, 2*nslots*rpe output rows. */
#include <kuda.h>
#include "q8_0_repack.h"
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#define CHECK(c) do{ CUresult r_=(c); if(r_){ const char*s_=0; kuGetErrorString(r_,&s_); fprintf(stderr,"%s:%d %s (%d)\n",__FILE__,__LINE__,s_?s_:"err",r_); return 1; } }while(0)
static uint32_t rs=777; static uint32_t rnd(void){ rs^=rs<<13; rs^=rs>>17; rs^=rs<<5; return rs; }
static float h2f(uint16_t h){ uint32_t s=(h>>15)&1,e=(h>>10)&31,m=h&1023; float f; if(!e) f=ldexpf((float)m,-24); else if(e==31) f=INFINITY; else f=ldexpf((float)(m|1024),(int)e-25); return s?-f:f; }
static uint16_t f2h(float f){ int e; float m=frexpf(f,&e); int he=e-1+15; uint32_t mant=(uint32_t)lrintf((fabsf(m)*2-1)*1024); if(mant==1024){mant=0;he++;} return (uint16_t)((f<0?0x8000:0)|(he<<10)|mant); }
int main(int argc,char**argv){
  if(argc<8){ fprintf(stderr,"usage: q8moe_test IMAGE RPE K NEXP NSLOTS XSHARED FUSE [ITERS]\n"); return 2; }
  unsigned rpe=atoi(argv[2]),K=atoi(argv[3]),ne=atoi(argv[4]),ns=atoi(argv[5]); int xsh=atoi(argv[6]),fuse=atoi(argv[7]),iters=argc>8?atoi(argv[8]):100;
  if(K%256||ns>ne){ fprintf(stderr,"bad args\n"); return 2; }
  unsigned nmat=fuse?2:1; size_t rowb=K/32*34, eb=(size_t)rpe*rowb, mb=(size_t)ne*eb, wbytes=mb*nmat;
  uint8_t*w=malloc(wbytes); for(size_t i=0;i<wbytes/34;i++){ uint8_t*p=w+i*34; uint16_t h=f2h(0.002f+0.0001f*(rnd()%100)); memcpy(p,&h,2); for(int j=0;j<32;j++) p[2+j]=(uint8_t)(int8_t)((int)(rnd()%255)-127); }
  int*ids=malloc(ns*4); for(unsigned s=0;s<ns;s++){ int e; again: e=rnd()%ne; for(unsigned t=0;t<s;t++) if(ids[t]==e) goto again; ids[s]=e; }
  size_t nx=xsh?K:(size_t)ns*K; float*x=malloc(nx*4); for(size_t i=0;i<nx;i++) x[i]=((int)(rnd()%2001)-1000)*0.001f;
  size_t ny=(size_t)nmat*ns*rpe; double*ref=malloc(ny*8); float*y=malloc(ny*4); double mx=0;
  for(unsigned m=0;m<nmat;m++) for(unsigned s=0;s<ns;s++) for(unsigned r=0;r<rpe;r++){ const uint8_t*row=w+m*mb+(size_t)ids[s]*eb+(size_t)r*rowb; const float*xx=x+(xsh?0:(size_t)s*K); double a=0;
    for(unsigned b=0;b<K/32;b++){ uint16_t h; memcpy(&h,row+b*34,2); double d=h2f(h),t=0; for(int j=0;j<32;j++) t+=(double)(int8_t)row[b*34+2+j]*xx[b*32+j]; a+=d*t; }
    ref[((size_t)m*ns+s)*rpe+r]=a; if(fabs(a)>mx) mx=fabs(a); }
  CHECK(kuInit(0)); CUdevice dev; CHECK(kuDeviceGet(&dev,0)); CUcontext ctx; CHECK(kuCtxCreate(&ctx,0,dev)); CUmodule mod; CHECK(kuModuleLoad(&mod,argv[1]));
  CUfunction fn; CHECK(kuModuleGetFunction(&fn,mod,"q8_0p_moe_gemv"));
  CUdeviceptr dw,di,dx,dy; CHECK(kuMemAlloc(&dw,wbytes)); CHECK(kuMemAlloc(&di,ns*4)); CHECK(kuMemAlloc(&dx,nx*4)); CHECK(kuMemAlloc(&dy,ny*4));
  uint8_t*pk=malloc(wbytes); q8_0_repack_units(pk,w,wbytes/272); CHECK(kuMemcpyHtoD(dw,pk,wbytes)); free(pk);
  CHECK(kuMemcpyHtoD(di,ids,ns*4)); CHECK(kuMemcpyHtoD(dx,x,nx*4));
  int p4=rpe,p5=K,p6=(int)(eb/16),p7=xsh?0:(int)K,p8=ns,p9=fuse?(int)(mb/16):0; void*a[]={&dw,&di,&dx,&dy,&p4,&p5,&p6,&p7,&p8,&p9};
  unsigned rows=(unsigned)ny, RPW=getenv("RPW")?atoi(getenv("RPW")):16, G=(rows+RPW-1)/RPW; CHECK(kuLaunchKernel(fn,G,1,1,128,1,1,0,NULL,a,NULL)); CHECK(kuCtxSynchronize()); CHECK(kuMemcpyDtoH(y,dy,ny*4));
  double me=0; size_t wi=0; for(size_t i=0;i<ny;i++){ double e=fabs(y[i]-ref[i]); if(e>me){ me=e; wi=i; } }
  for(int i=0;i<iters;i++) CHECK(kuLaunchKernel(fn,G,1,1,128,1,1,0,NULL,a,NULL)); CHECK(kuCtxSynchronize());
  printf("bytes read per launch %.2f MB\n",(double)nmat*ns*eb/1e6);
  printf("q8_0p_moe_gemv rpe=%u K=%u nexp=%u nslots=%u xshared=%d fuse=%d: max|err|=%.3e (row %zu ref %.4f got %.4f) relative-to-max|y| %.2e -> %s\n",rpe,K,ne,ns,xsh,fuse,me,wi,ref[wi],y[wi],me/mx,me/mx<1e-5?"PASS":"FAIL");
  CHECK(kuCtxDestroy(ctx)); return 0; }
