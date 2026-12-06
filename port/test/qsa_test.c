/* qsa_test: one qwen4exp QSA attention layer (ctx <= 2048: every cell selected = dense GQA) decoded token by token on the GPU with REAL weights:
 *   q8_0p_gemv(Wq|Wk|Wv fused, 9216 x 2048) -> qsa_prep -> attention_decode_gqa (16 q / 2 kv heads, hd 256, f32 KV cache) -> qsa_gate -> q8_0p_gemv(Wo, 2048 x 4096)
 * plus a rope-precision test of qsa_prep at large positions against a double reference.
 * usage: qsa_test IMAGE WDIR DUMPDIR REFFILE LAYER NTOK [ITERS]   (REFFILE from `QSA_OUT=f qsa_ref ...`) */
#include <kuda.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "q8_0_repack.h"
#define CHECK(c) do{ CUresult r_=(c); if(r_){ const char*s_=0; kuGetErrorString(r_,&s_); fprintf(stderr,"%s:%d %s (%d)\n",__FILE__,__LINE__,s_?s_:"err",r_); return 1; } }while(0)
#define E 2048
#define MAXCTX 2048
static void *rd(const char*dir,const char*name,size_t*n){ char p[512]; snprintf(p,sizeof p,"%s/%s",dir,name); FILE*f=fopen(p,"rb"); if(!f){ fprintf(stderr,"cannot open %s\n",p); exit(2);} fseek(f,0,SEEK_END); long sz=ftell(f); fseek(f,0,SEEK_SET); void*b=malloc(sz); if(fread(b,1,sz,f)!=(size_t)sz) exit(3); fclose(f); if(n)*n=sz; return b; }
static uint32_t rs=987654321; static uint32_t rnd(void){ rs^=rs<<13; rs^=rs>>17; rs^=rs<<5; return rs; }
int main(int argc,char**argv){
  if(argc<7) return 2; const char*img=argv[1],*wd=argv[2],*dd=argv[3],*rf=argv[4]; int L=atoi(argv[5]),nt=atoi(argv[6]),iters=argc>7?atoi(argv[7]):0; char nm[256];
  size_t nq,nk,nv,no; snprintf(nm,sizeof nm,"blk.%d.attn_q.weight.bin",L); uint8_t*wq=rd(wd,nm,&nq); snprintf(nm,sizeof nm,"blk.%d.attn_k.weight.bin",L); uint8_t*wk=rd(wd,nm,&nk);
  snprintf(nm,sizeof nm,"blk.%d.attn_v.weight.bin",L); uint8_t*wv=rd(wd,nm,&nv); snprintf(nm,sizeof nm,"blk.%d.attn_output.weight.bin",L); uint8_t*wo=rd(wd,nm,&no);
  size_t n1=nq+nk+nv; uint8_t*wc=malloc(n1); memcpy(wc,wq,nq); memcpy(wc+nq,wk,nk); memcpy(wc+nq+nk,wv,nv);
  uint8_t*pc=malloc(n1),*po=malloc(no); q8_0_repack_units(pc,wc,n1/272); q8_0_repack_units(po,wo,no/272);
  float*norms=malloc((512+MAXCTX*64)*4); for(int p_=0;p_<MAXCTX;p_++) for(int i=0;i<32;i++){ double th=p_*pow(1e7,-2.0*i/64); norms[512+p_*64+2*i]=(float)cos(th); norms[512+p_*64+2*i+1]=(float)sin(th); }
   snprintf(nm,sizeof nm,"blk.%d.attn_q_norm.weight.bin",L); memcpy(norms,rd(wd,nm,0),1024); snprintf(nm,sizeof nm,"blk.%d.attn_k_norm.weight.bin",L); memcpy(norms+256,rd(wd,nm,0),1024);
  snprintf(nm,sizeof nm,"hc_mixed-%d.0.f32",L); float*hm=rd(dd,nm,0); snprintf(nm,sizeof nm,"attn_output-%d.0.f32",L); float*lout=rd(dd,nm,0);
  size_t rn; double*ref=rd(".",rf,&rn);
  CHECK(kuInit(0)); CUdevice dev; CHECK(kuDeviceGet(&dev,0)); CUcontext ctx; CHECK(kuCtxCreate(&ctx,0,dev)); CUmodule mod; CHECK(kuModuleLoad(&mod,img));
  CUfunction fg,fp,fa,fq; CHECK(kuModuleGetFunction(&fg,mod,"q8_0p_gemv")); CHECK(kuModuleGetFunction(&fp,mod,"qsa_prep")); CHECK(kuModuleGetFunction(&fa,mod,"attention_decode_gqa")); CHECK(kuModuleGetFunction(&fq,mod,"qsa_gate"));
  CUdeviceptr dW,dO,dx,dy,dn,dq,dkv,dat,dga,dlo,dpad; int R1=9216;
  CHECK(kuMemAlloc(&dW,n1)); CHECK(kuMemAlloc(&dO,no)); CHECK(kuMemAlloc(&dx,E*4)); CHECK(kuMemAlloc(&dy,R1*4)); CHECK(kuMemAlloc(&dn,(512+MAXCTX*64)*4)); CHECK(kuMemAlloc(&dq,4096*4));
  CHECK(kuMemAlloc(&dkv,(size_t)2*MAXCTX*512*4)); CHECK(kuMemAlloc(&dat,4096*4)); CHECK(kuMemAlloc(&dga,4096*4)); CHECK(kuMemAlloc(&dlo,E*4)); CHECK(kuMemAlloc(&dpad,64));
  CHECK(kuMemcpyHtoD(dW,pc,n1)); CHECK(kuMemcpyHtoD(dO,po,no)); CHECK(kuMemcpyHtoD(dn,norms,(512+MAXCTX*64)*4));
  CUdeviceptr dK=dkv, dV=dkv+(size_t)MAXCTX*512*4;
  int k1=E,k2=4096,r2=E,voff=MAXCTX*512,z=0,H=16,KVH=2,HD=256,maxpos=MAXCTX; float eps=9.999999974752427e-07f,scale=1.0f/16.0f;
  double worst=0,rmax=0,dl=0; float*lo=malloc(E*4);
  for(int t=0;t<nt;t++){
    int pos=t,plen=t+1; CHECK(kuMemcpyHtoD(dx,hm+(size_t)t*E,E*4));
    void*a1[]={&dW,&dx,&dy,&R1,&k1}; void*a2[]={&dy,&dn,&dq,&dkv,&pos,&voff,&z,&z,&z,&eps}; void*a3[]={&dq,&dK,&dV,&dat,&H,&KVH,&HD,&plen,&maxpos,&scale};
    void*a4[]={&dat,&dy,&dga,&dpad,&z,&z,&z,&z,&z,&eps}; void*a5[]={&dO,&dga,&dlo,&r2,&k2};
    CHECK(kuLaunchKernel(fg,(R1+31)/32,1,1,128,1,1,0,NULL,a1,NULL)); CHECK(kuLaunchKernel(fp,20,1,1,64,1,1,0,NULL,a2,NULL)); CHECK(kuLaunchKernel(fa,16,1,1,64,1,1,0,NULL,a3,NULL));
    CHECK(kuLaunchKernel(fq,64,1,1,64,1,1,0,NULL,a4,NULL)); CHECK(kuLaunchKernel(fg,(E+31)/32,1,1,128,1,1,0,NULL,a5,NULL)); CHECK(kuCtxSynchronize());
    CHECK(kuMemcpyDtoH(lo,dlo,E*4));
    for(int i=0;i<E;i++){ double d=fabs(lo[i]-ref[(size_t)t*E+i]); if(d>worst)worst=d; if(fabs(ref[(size_t)t*E+i])>rmax)rmax=fabs(ref[(size_t)t*E+i]); double d2=fabs(lo[i]-lout[(size_t)t*E+i]); if(d2>dl)dl=d2; }
  }
  int ok1=worst<2e-5*rmax;
  printf("qsa_test layer %d ntok=%d vs fp64 reference: attn_output max|d| %.3e (max %.3e); vs llama.cpp dump %.3e (f16 KV cache + Q8_0 activations there) -> %s\n",L,nt,worst,rmax,dl,ok1?"PASS":"FAIL");
  /* rope / norm precision at large positions: random y, qsa_prep at pos P vs double reference of norm+rope */
  int ok2=1; int Ps[]={1,300,1999,2047}; float*y=malloc(R1*4),*q=malloc(4096*4),*kvr=malloc((size_t)2*512*4);
  for(int pi=0;pi<4;pi++){ int pos=Ps[pi]; for(int i=0;i<R1;i++) y[i]=((int)(rnd()%2001)-1000)*0.004f; CHECK(kuMemcpyHtoD(dy,y,R1*4));
    void*a2[]={&dy,&dn,&dq,&dkv,&pos,&voff,&z,&z,&z,&eps}; CHECK(kuLaunchKernel(fp,20,1,1,64,1,1,0,NULL,a2,NULL)); CHECK(kuCtxSynchronize());
    CHECK(kuMemcpyDtoH(q,dq,4096*4)); CHECK(kuMemcpyDtoH(kvr,dkv+(size_t)pos*2*256*4,2*256*4));
    double me=0,mr=0; for(int h=0;h<18;h++){ const float*src=h<16?y+h*512:y+8192+(h-16)*256; const float*w=h<16?norms:norms+256; double x[256],ss=0; for(int d=0;d<256;d++){ x[d]=src[d]; ss+=x[d]*x[d]; } double r=1/sqrt(ss/256+(double)eps); for(int d=0;d<256;d++) x[d]=x[d]*r*w[d];
      for(int i=0;i<32;i++){ double th=pos*pow(1e7,-2.0*i/64),c=cos(th),s=sin(th),a=x[i],b=x[i+32]; x[i]=a*c-b*s; x[i+32]=a*s+b*c; }
      const float*got=h<16?q+h*256:kvr+(h-16)*256; for(int d=0;d<256;d++){ double e=fabs(got[d]-x[d]); if(e>me)me=e; if(fabs(x[d])>mr)mr=fabs(x[d]); } }
    printf("  prep at pos %4d: max|d| %.3e (max %.3e)\n",pos,me,mr); if(me>2e-5*mr) ok2=0; }
  printf("  rope precision -> %s\n",ok2?"PASS":"FAIL");
  if(iters){ enum{NC=8}; CUdeviceptr cW[NC],cO[NC]; for(int c=0;c<NC;c++){ CHECK(kuMemAlloc(&cW[c],n1)); CHECK(kuMemAlloc(&cO[c],no)); CHECK(kuMemcpyHtoD(cW[c],pc,n1)); CHECK(kuMemcpyHtoD(cO[c],po,no)); }
    int pos=1023,plen=1024; for(int i=0;i<iters;i++){ int c=i%NC; void*a1[]={&cW[c],&dx,&dy,&R1,&k1}; void*a2[]={&dy,&dn,&dq,&dkv,&pos,&voff,&z,&z,&z,&eps}; void*a3[]={&dq,&dK,&dV,&dat,&H,&KVH,&HD,&plen,&maxpos,&scale};
      void*a4[]={&dat,&dy,&dga,&dpad,&z,&z,&z,&z,&z,&eps}; void*a5[]={&cO[c],&dga,&dlo,&r2,&k2};
      CHECK(kuLaunchKernel(fg,(R1+31)/32,1,1,128,1,1,0,NULL,a1,NULL)); CHECK(kuLaunchKernel(fp,20,1,1,64,1,1,0,NULL,a2,NULL)); CHECK(kuLaunchKernel(fa,16,1,1,64,1,1,0,NULL,a3,NULL)); CHECK(kuLaunchKernel(fq,64,1,1,64,1,1,0,NULL,a4,NULL)); CHECK(kuLaunchKernel(fg,(E+31)/32,1,1,128,1,1,0,NULL,a5,NULL)); } }
  CHECK(kuCtxSynchronize()); CHECK(kuCtxDestroy(ctx)); return (ok1&&ok2)?0:1; }
