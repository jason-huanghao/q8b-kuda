/* hc_test: qwen4exp hyper-connection mix + combine on the GPU (hc_norm -> q8_0p_gemv_tk -> hc_gate_mix -> hc_combine) with REAL layer weights.
 * Weights: raw GGUF bytes from moe/ref/extract_weights.py (Q8_0 + F32), inputs: tensor dumps of llama.cpp (moe/tools/dump_tensors).
 * Checked against a double-precision CPU reference computed from the same fp32 inputs and Q8_0 weights (no activation quantization).
 * usage: hc_test IMAGE.q8b WDIR DUMPDIR LAYER attn|ffn NTOK [ITERS]   (layer 0 attn only: residual = repeated embedding, block out = linear_attn_out-0.0) */
#include <kuda.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "q8_0_repack.h"
#define CHECK(c) do{ CUresult r_=(c); if(r_){ const char*s_=0; kuGetErrorString(r_,&s_); fprintf(stderr,"%s:%d %s (%d)\n",__FILE__,__LINE__,s_?s_:"err",r_); return 1; } }while(0)
#define E 2048
#define HC 4
#define LR 256
static float h2f(uint16_t h){ uint32_t s=(h>>15)&1,e=(h>>10)&31,m=h&1023; float v; if(!e) v=ldexpf((float)m,-24); else if(e==31) v=m?NAN:INFINITY; else v=ldexpf((float)(m+1024),(int)e-25); return s?-v:v; }
static void *rd(const char*dir,const char*name,size_t*n){ char p[512]; snprintf(p,sizeof p,"%s/%s",dir,name); FILE*f=fopen(p,"rb"); if(!f){ fprintf(stderr,"cannot open %s\n",p); exit(2);} fseek(f,0,SEEK_END); long sz=ftell(f); fseek(f,0,SEEK_SET); void*b=malloc(sz); if(fread(b,1,sz,f)!=(size_t)sz) exit(3); fclose(f); if(n)*n=sz; return b; }
static double *deq8(const uint8_t*b,int rows,int cols){ double*o=malloc(sizeof(double)*rows*cols); for(long i=0;i<(long)rows*cols/32;i++){ const uint8_t*p=b+i*34; uint16_t h; memcpy(&h,p,2); double d=h2f(h); for(int j=0;j<32;j++) o[i*32+j]=d*(int8_t)p[2+j]; } return o; }
static double emax(const float*a,const double*r,long n,double*mr){ double m=0; *mr=0; for(long i=0;i<n;i++){ double d=fabs(a[i]-r[i]); if(d>m)m=d; if(fabs(r[i])>*mr)*mr=fabs(r[i]); } return m; }
int main(int argc,char**argv){
  if(argc<7) return 2; const char*img=argv[1],*wd=argv[2],*dd=argv[3]; int L=atoi(argv[4]); const char*pre=argv[5]; int nt=atoi(argv[6]); int iters=argc>7?atoi(argv[7]):0;
  int occ=strcmp(pre,"attn")?1:0; if(L!=0||occ){ fprintf(stderr,"only layer 0 attn has the dumped residual + block output\n"); return 2; }
  const float eps=9.999999974752427e-07f; char nm[256];
  snprintf(nm,sizeof nm,"blk.%d.hc_%s_norm.weight.bin",L,pre); float*g=rd(wd,nm,0);
  size_t n1,n2; snprintf(nm,sizeof nm,"blk.%d.hc_%s_down_inject.weight.bin",L,pre); uint8_t*wdi=rd(wd,nm,&n1);
  snprintf(nm,sizeof nm,"blk.%d.hc_%s_up.weight.bin",L,pre); uint8_t*wup=rd(wd,nm,&n2);
  double*Wdi=deq8(wdi,LR+HC,HC*E),*Wup=deq8(wup,HC*E,LR);
  float*emb=rd(dd,"model.input_embed.0.f32",0),*bo=rd(dd,"linear_attn_out-0.0.f32",0);
  float*llmix=rd(dd,"hc_mixed-0.0.f32",0),*llcomb=rd(dd,"hc_combine-0.0.f32",0);
  uint8_t*pdi=malloc(n1),*pup=malloc(n2); q8_0_repack_units(pdi,wdi,n1/272); q8_0_repack_units(pup,wup,n2/272);
  CHECK(kuInit(0)); CUdevice dev; CHECK(kuDeviceGet(&dev,0)); CUcontext ctx; CHECK(kuCtxCreate(&ctx,0,dev)); CUmodule mod; CHECK(kuModuleLoad(&mod,img));
  CUfunction fn,fk,fm,fc; CHECK(kuModuleGetFunction(&fn,mod,"hc_norm")); CHECK(kuModuleGetFunction(&fk,mod,"q8_0p_gemv_tk")); CHECK(kuModuleGetFunction(&fm,mod,"hc_gate_mix")); CHECK(kuModuleGetFunction(&fc,mod,"hc_combine"));
  CUdeviceptr dx,dg,dxn,dli,dwdi,dwup,dmix,dbo,dout,dpad;
  CHECK(kuMemAlloc(&dx,HC*E*4)); CHECK(kuMemAlloc(&dg,HC*E*4)); CHECK(kuMemAlloc(&dxn,HC*E*4)); CHECK(kuMemAlloc(&dli,(LR+HC)*4+64)); CHECK(kuMemAlloc(&dwdi,n1)); CHECK(kuMemAlloc(&dwup,n2));
  CHECK(kuMemAlloc(&dmix,E*4)); CHECK(kuMemAlloc(&dbo,E*4)); CHECK(kuMemAlloc(&dout,HC*E*4)); CHECK(kuMemAlloc(&dpad,64));
  CHECK(kuMemcpyHtoD(dg,g,HC*E*4)); CHECK(kuMemcpyHtoD(dwdi,pdi,n1)); CHECK(kuMemcpyHtoD(dwup,pup,n2));
  int Ei=E,hc=HC,z=0,nrow=LR+HC,kk=HC*E,off=LR; float fe=eps,sc=1.0f/HC;
  void*a_n[]={&dx,&dg,&dxn,&dpad,&Ei,&hc,&z,&z,&z,&fe};
  void*a_k[]={&dwdi,&dxn,&dli,&nrow,&kk};
  void*a_m[]={&dwup,&dli,&dxn,&dmix,&Ei,&z,&z,&z,&z,&sc};
  void*a_c[]={&dx,&dbo,&dli,&dout,&Ei,&off,&hc,&z,&z,&sc};
  int g_c=(HC*E/4+63)/64;
  double wxn=0,wli=0,wmix=0,wcomb=0,rxn=1,rli=1,rmix=1,rcomb=1,wl1=0,wl2=0,r1=1,r2=1;
  float*x=malloc(HC*E*4),*xn=malloc(HC*E*4),*li=malloc((LR+HC)*4),*mix=malloc(E*4),*out=malloc(HC*E*4);
  double*Xn=malloc(8*HC*E),*Li=malloc(8*(LR+HC)),*Mix=malloc(8*E),*Out=malloc(8*HC*E),*gate=malloc(8*HC*E);
  for(int t=0;t<nt;t++){
    for(int s=0;s<HC;s++) memcpy(x+s*E,emb+(size_t)t*E,E*4);
    CHECK(kuMemcpyHtoD(dx,x,HC*E*4)); CHECK(kuMemcpyHtoD(dbo,bo+(size_t)t*E,E*4));
    CHECK(kuLaunchKernel(fn,HC,1,1,64,1,1,0,NULL,a_n,NULL));
    CHECK(kuLaunchKernel(fk,(nrow+3)/4,1,1,64,1,1,0,NULL,a_k,NULL));
    CHECK(kuLaunchKernel(fm,E/8,1,1,64,1,1,0,NULL,a_m,NULL));
    CHECK(kuLaunchKernel(fc,g_c,1,1,64,1,1,0,NULL,a_c,NULL)); CHECK(kuCtxSynchronize());
    CHECK(kuMemcpyDtoH(xn,dxn,HC*E*4)); CHECK(kuMemcpyDtoH(li,dli,(LR+HC)*4)); CHECK(kuMemcpyDtoH(mix,dmix,E*4)); CHECK(kuMemcpyDtoH(out,dout,HC*E*4));
    /* double reference */
    for(int s=0;s<HC;s++){ double ss=0; for(int i=0;i<E;i++) ss+=(double)x[s*E+i]*x[s*E+i]; double r=1.0/sqrt(ss/E+(double)eps); for(int i=0;i<E;i++) Xn[s*E+i]=x[s*E+i]*r*g[s*E+i]; }
    double lo[LR]; for(int r=0;r<LR+HC;r++){ double a=0; for(int k=0;k<HC*E;k++) a+=Wdi[(long)r*HC*E+k]*Xn[k]; Li[r]=a; if(r<LR) lo[r]=a/HC/(1+exp(-a/HC)); }
    for(int r=0;r<HC*E;r++){ double a=0; for(int k=0;k<LR;k++) a+=Wup[(long)r*LR+k]*lo[k]; gate[r]=a; }
    for(int i=0;i<E;i++){ double a=0; for(int s=0;s<HC;s++) a+=Xn[s*E+i]/(1+exp(-gate[s*E+i])); Mix[i]=a/HC; }
    for(int s=0;s<HC;s++){ double w=2/(1+exp(-Li[LR+s]/HC)); for(int i=0;i<E;i++) Out[s*E+i]=x[s*E+i]+(double)bo[(size_t)t*E+i]*w; }
    double m,mr; m=emax(xn,Xn,HC*E,&mr); if(m>wxn)wxn=m; if(mr>0)rxn=mr;
    m=emax(li,Li,LR+HC,&mr); if(m>wli)wli=m; rli=mr;
    m=emax(mix,Mix,E,&mr); if(m>wmix)wmix=m; rmix=mr;
    m=emax(out,Out,HC*E,&mr); if(m>wcomb)wcomb=m; rcomb=mr;
    /* informational: GPU vs the llama.cpp dump (llama.cpp quantizes activations to Q8_0, so ~1e-4 relative is expected) */
    double dm=0,dc=0; for(int i=0;i<E;i++){ double d=fabs(mix[i]-llmix[(size_t)t*E+i]); if(d>dm)dm=d; } for(int i=0;i<HC*E;i++){ double d=fabs(out[i]-llcomb[(size_t)t*HC*E+i]); if(d>dc)dc=d; }
    if(dm>wl1)wl1=dm; if(dc>wl2)wl2=dc;
  }
  int ok = wxn<1e-4*rxn && wli<2e-4*rli && wmix<1e-4*rmix && wcomb<1e-5*rcomb+1e-6;
  printf("hc_test layer %d %s ntok=%d vs fp64 reference (max|d| / max|ref|):\n  hc_norm  %.3e / %.3e\n  li (gemv)%.3e / %.3e\n  mixed    %.3e / %.3e\n  combine  %.3e / %.3e\n",L,pre,nt,wxn,rxn,wli,rli,wmix,rmix,wcomb,rcomb);
  printf("  vs llama.cpp dump: mixed max|d| %.3e, combine max|d| %.3e (llama.cpp CPU quantizes activations)\n  -> %s\n",wl1,wl2,ok?"PASS":"FAIL");
  /* timing: rotate through NC copies of the two weight matrices (NC*4.5 MB >> GPU caches) so every launch reads cold weights, like successive layers do */
  enum { NC=32 }; CUdeviceptr cwdi[NC],cwup[NC];
  for(int c=0;c<NC&&iters;c++){ CHECK(kuMemAlloc(&cwdi[c],n1)); CHECK(kuMemAlloc(&cwup[c],n2)); CHECK(kuMemcpyHtoD(cwdi[c],pdi,n1)); CHECK(kuMemcpyHtoD(cwup[c],pup,n2)); }
  for(int i=0;i<iters;i++){ void*ak[]={&cwdi[i%NC],&dxn,&dli,&nrow,&kk}; void*am[]={&cwup[i%NC],&dli,&dxn,&dmix,&Ei,&z,&z,&z,&z,&sc};
    CHECK(kuLaunchKernel(fn,HC,1,1,64,1,1,0,NULL,a_n,NULL)); CHECK(kuLaunchKernel(fk,(nrow+3)/4,1,1,64,1,1,0,NULL,ak,NULL)); CHECK(kuLaunchKernel(fm,E/8,1,1,64,1,1,0,NULL,am,NULL)); CHECK(kuLaunchKernel(fc,g_c,1,1,64,1,1,0,NULL,a_c,NULL)); }
  CHECK(kuCtxSynchronize()); CHECK(kuCtxDestroy(ctx)); return ok?0:1; }
