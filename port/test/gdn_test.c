/* gdn_test: one qwen4exp GatedDeltaNet layer decoded token by token on the GPU with REAL weights:
 *   q8_0p_gemv(qkvz+beta_alpha fused, 12352 x 2048) -> gdn_pre -> gdn_delta -> gdn_post -> q8_0p_gemv(ssm_out, 2048 x 4096)
 * Inputs: hc_mixed dump of llama.cpp (the layer's normalized input), weights from moe/ref/extract_weights.py, fp64 reference from moe/ref/gdn_ref.c (GDN_OUT file).
 * usage: gdn_test IMAGE WDIR DUMPDIR REFFILE LAYER NTOK [ITERS] */
#include <kuda.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "q8_0_repack.h"
#define CHECK(c) do{ CUresult r_=(c); if(r_){ const char*s_=0; kuGetErrorString(r_,&s_); fprintf(stderr,"%s:%d %s (%d)\n",__FILE__,__LINE__,s_?s_:"err",r_); return 1; } }while(0)
#define E 2048
static void *rd(const char*dir,const char*name,size_t*n){ char p[512]; snprintf(p,sizeof p,"%s/%s",dir,name); FILE*f=fopen(p,"rb"); if(!f){ fprintf(stderr,"cannot open %s\n",p); exit(2);} fseek(f,0,SEEK_END); long sz=ftell(f); fseek(f,0,SEEK_SET); void*b=malloc(sz); if(fread(b,1,sz,f)!=(size_t)sz) exit(3); fclose(f); if(n)*n=sz; return b; }
static double mxd(const float*a,const double*r,long n,double*mr){ double m=0; *mr=0; for(long i=0;i<n;i++){ double d=fabs(a[i]-r[i]); if(d>m)m=d; if(fabs(r[i])>*mr)*mr=fabs(r[i]); } return m; }
int main(int argc,char**argv){
  if(argc<7) return 2; const char*img=argv[1],*wd=argv[2],*dd=argv[3],*rf=argv[4]; int L=atoi(argv[5]),nt=atoi(argv[6]),iters=argc>7?atoi(argv[7]):0; char nm[256];
  size_t n1,n2,n3; snprintf(nm,sizeof nm,"blk.%d.attn_qkv_gate.weight.bin",L); uint8_t*wq=rd(wd,nm,&n1);
  snprintf(nm,sizeof nm,"blk.%d.ssm_beta_alpha.weight.bin",L); uint8_t*wb=rd(wd,nm,&n2);
  snprintf(nm,sizeof nm,"blk.%d.ssm_out.weight.bin",L); uint8_t*wo=rd(wd,nm,&n3);
  uint8_t*wc=malloc(n1+n2); memcpy(wc,wq,n1); memcpy(wc+n1,wb,n2);                       /* qkvz rows then beta/alpha rows: one GEMV */
  uint8_t*pc=malloc(n1+n2),*po=malloc(n3); q8_0_repack_units(pc,wc,(n1+n2)/272); q8_0_repack_units(po,wo,n3/272);
  float*params=malloc((32768+64)*4); snprintf(nm,sizeof nm,"blk.%d.ssm_conv1d.weight.bin",L); memcpy(params,rd(wd,nm,0),32768*4);
  snprintf(nm,sizeof nm,"blk.%d.ssm_dt.bias.bin",L); memcpy(params+32768,rd(wd,nm,0),128); snprintf(nm,sizeof nm,"blk.%d.ssm_a.bin",L); memcpy(params+32800,rd(wd,nm,0),128);
  float*nw=rd(wd,"blk.0.ssm_norm.weight.bin",0); float*hm=rd(dd,"hc_mixed-0.0.f32",0); float*llo=rd(dd,"linear_attn_out-0.0.f32",0); float*lao=rd(dd,"attn_output-0.0.f32",0);
  size_t rn; double*ref=rd(".",rf,&rn); int ntr=(int)((rn-(size_t)32*128*128*8)/(8*(size_t)(E+4096))); if(nt>ntr){ fprintf(stderr,"reference holds only %d tokens\n",ntr); return 2; }
  double*rlo=ref,*rao=ref+(size_t)ntr*E,*rst=ref+(size_t)ntr*E+(size_t)ntr*4096;
  CHECK(kuInit(0)); CUdevice dev; CHECK(kuDeviceGet(&dev,0)); CUcontext ctx; CHECK(kuCtxCreate(&ctx,0,dev)); CUmodule mod; CHECK(kuModuleLoad(&mod,img));
  CUfunction fg,fp,fd,fq; CHECK(kuModuleGetFunction(&fg,mod,"q8_0p_gemv")); CHECK(kuModuleGetFunction(&fp,mod,"gdn_pre")); CHECK(kuModuleGetFunction(&fd,mod,"gdn_delta")); CHECK(kuModuleGetFunction(&fq,mod,"gdn_post"));
  CUfunction fo; CHECK(kuModuleGetFunction(&fo,mod,"q8_0p_gemv"));
  CUdeviceptr dW,dO,dx,dy,dpar,dcs,dst,dao,dnw,dfo,dlo,dpad; int R1=12288+64;
  CHECK(kuMemAlloc(&dW,n1+n2)); CHECK(kuMemAlloc(&dO,n3)); CHECK(kuMemAlloc(&dx,E*4)); CHECK(kuMemAlloc(&dy,(size_t)R1*4)); CHECK(kuMemAlloc(&dpar,(32768+64)*4)); CHECK(kuMemAlloc(&dcs,8192*3*4));
  CHECK(kuMemAlloc(&dst,(size_t)32*128*128*4)); CHECK(kuMemAlloc(&dao,4096*4)); CHECK(kuMemAlloc(&dnw,128*4)); CHECK(kuMemAlloc(&dfo,4096*4)); CHECK(kuMemAlloc(&dlo,E*4)); CHECK(kuMemAlloc(&dpad,64));
  CHECK(kuMemcpyHtoD(dW,pc,n1+n2)); CHECK(kuMemcpyHtoD(dO,po,n3)); CHECK(kuMemcpyHtoD(dpar,params,(32768+64)*4)); CHECK(kuMemcpyHtoD(dnw,nw,128*4));
  float*z0=calloc(8192*3,4); CHECK(kuMemcpyHtoD(dcs,z0,8192*3*4)); float*zs=calloc((size_t)32*128*128,4); CHECK(kuMemcpyHtoD(dst,zs,(size_t)32*128*128*4));
  int ba=12288,zoff=8192,z=0,k1=E,k2=4096,r2=E; float eps=9.999999974752427e-07f, l2=1e-6f;
  void*a1[]={&dW,&dx,&dy,&R1,&k1};
  void*a2[]={&dy,&dpar,&dcs,&dpad,&ba,&z,&z,&z,&z,&l2};
  void*a3[]={&dy,&dst,&dao,&dy,&ba,&z,&z,&z,&z,&eps};
  void*a4[]={&dao,&dy,&dnw,&dfo,&zoff,&z,&z,&z,&z,&eps};
  void*a5[]={&dO,&dfo,&dlo,&r2,&k2};
  double wlo=0,rlo_m=0,wao=0,rao_m=0,llo_d=0,lao_d=0; float*lo=malloc(E*4),*ao=malloc(4096*4);
  for(int t=0;t<nt;t++){
    CHECK(kuMemcpyHtoD(dx,hm+(size_t)t*E,E*4));
    CHECK(kuLaunchKernel(fg,(R1+31)/32,1,1,128,1,1,0,NULL,a1,NULL)); CHECK(kuLaunchKernel(fp,65,1,1,64,1,1,0,NULL,a2,NULL)); CHECK(kuLaunchKernel(fd,512,1,1,64,1,1,0,NULL,a3,NULL));
    CHECK(kuLaunchKernel(fq,32,1,1,64,1,1,0,NULL,a4,NULL)); CHECK(kuLaunchKernel(fo,(E+31)/32,1,1,128,1,1,0,NULL,a5,NULL)); CHECK(kuCtxSynchronize());
    CHECK(kuMemcpyDtoH(lo,dlo,E*4)); CHECK(kuMemcpyDtoH(ao,dao,4096*4)); double mr;
    double m=mxd(lo,rlo+(size_t)t*E,E,&mr); if(m>wlo)wlo=m; if(mr>rlo_m)rlo_m=mr; m=mxd(ao,rao+(size_t)t*4096,4096,&mr); if(m>wao)wao=m; if(mr>rao_m)rao_m=mr;
    for(int i=0;i<E;i++){ double d=fabs(lo[i]-llo[(size_t)t*E+i]); if(d>llo_d)llo_d=d; } for(int i=0;i<4096;i++){ double d=fabs(ao[i]-lao[(size_t)t*4096+i]); if(d>lao_d)lao_d=d; }
  }
  float*st=malloc((size_t)32*128*128*4); CHECK(kuMemcpyDtoH(st,dst,(size_t)32*128*128*4)); double mrs=1,wst=0; if(nt==ntr) wst=mxd(st,rst,(size_t)32*128*128,&mrs);
  int ok=wlo<2e-5*rlo_m+1e-6 && wao<2e-5*rao_m+1e-8 && (nt!=ntr || wst<2e-5*mrs);
  printf("gdn_test layer %d ntok=%d vs fp64 reference:\n  attn_output     max|d| %.3e (max %.3e)\n  linear_attn_out max|d| %.3e (max %.3e)\n  final state     max|d| %.3e (max %.3e)\n",L,nt,wao,rao_m,wlo,rlo_m,wst,mrs);
  printf("  vs llama.cpp dump: attn_output %.3e, linear_attn_out %.3e (llama.cpp quantizes activations to Q8_0)\n  -> %s\n",lao_d,llo_d,ok?"PASS":"FAIL");
  /* timing with rotated weights (cold), state keeps evolving (irrelevant for timing) */
  enum { NC=8 }; CUdeviceptr cW[NC],cO[NC],cS[NC];
  for(int c=0;c<NC&&iters;c++){ CHECK(kuMemAlloc(&cW[c],n1+n2)); CHECK(kuMemAlloc(&cO[c],n3)); CHECK(kuMemAlloc(&cS[c],(size_t)32*128*128*4)); CHECK(kuMemcpyHtoD(cW[c],pc,n1+n2)); CHECK(kuMemcpyHtoD(cO[c],po,n3)); CHECK(kuMemcpyHtoD(cS[c],zs,(size_t)32*128*128*4)); }
  for(int i=0;i<iters;i++){ int c=i%NC; void*b1[]={&cW[c],&dx,&dy,&R1,&k1}; void*b3[]={&dy,&cS[c],&dao,&dy,&ba,&z,&z,&z,&z,&eps}; void*b5[]={&cO[c],&dfo,&dlo,&r2,&k2};
    CHECK(kuLaunchKernel(fg,(R1+31)/32,1,1,128,1,1,0,NULL,b1,NULL)); CHECK(kuLaunchKernel(fp,65,1,1,64,1,1,0,NULL,a2,NULL)); CHECK(kuLaunchKernel(fd,512,1,1,64,1,1,0,NULL,b3,NULL));
    CHECK(kuLaunchKernel(fq,32,1,1,64,1,1,0,NULL,a4,NULL)); CHECK(kuLaunchKernel(fo,(E+31)/32,1,1,128,1,1,0,NULL,b5,NULL)); }
  CHECK(kuCtxSynchronize()); CHECK(kuCtxDestroy(ctx)); return ok?0:1; }
