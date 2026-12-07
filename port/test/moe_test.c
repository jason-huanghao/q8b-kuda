/* moe_test: one qwen4exp MoE FFN block on the GPU with REAL layer weights, token by token:
 *   F32 gemv (router logits 256 + shared-expert gate row) -> router_topk -> q?k_moe_gemv (gate+up fused dispatch) | q8_0p_gemv (shared gate+up) -> moe_act
 *   -> q?k_moe_gemv (down, per-slot x) | q8_0p_gemv (shared down) -> moe_combine
 * vs the fp64 reference of moe/ref/moe_ref.c (MOE_OUT file).  usage: moe_test IMAGE WDIR DUMPDIR REFFILE LAYER NTOK GU_TYPE DOWN_TYPE [ITERS] */
#include <kuda.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "q8_0_repack.h"
#include "q6k_repack.h"
#define CHECK(c) do{ CUresult r_=(c); if(r_){ const char*s_=0; kuGetErrorString(r_,&s_); fprintf(stderr,"%s:%d %s (%d)\n",__FILE__,__LINE__,s_?s_:"err",r_); return 1; } }while(0)
#define E 2048
#define FF 512
#define NU 8
static void *rd(const char*dir,const char*name,size_t*n){ char p[512]; snprintf(p,sizeof p,"%s/%s",dir,name); FILE*f=fopen(p,"rb"); if(!f){ fprintf(stderr,"cannot open %s\n",p); exit(2);} fseek(f,0,SEEK_END); long sz=ftell(f); fseek(f,0,SEEK_SET); void*b=malloc(sz); if(fread(b,1,sz,f)!=(size_t)sz) exit(3); fclose(f); if(n)*n=sz; return b; }
static const char*kname(int ty){ return ty==12?"q4k_moe_gemv":ty==13?"q5k_moe_gemv":"q6k_moe_gemv"; }          /* gate+up: 16 rows per workgroup, 64 threads */
static const char*kdn(int ty){ return ty==12?"q4k_moe_dn":ty==13?"q5k_moe_dn":"q6k_moe_gemv"; }               /* down: 64 rows per workgroup, 128 threads */
static int rpwof(int ty){ (void)ty; return 16; } static int rpwdn(int ty){ (void)ty; return 64; }   /* as scripts/build-vk-ops-turnip.sh and MOE_* in moe/engine/q4e.c */
static size_t rowb(int ty,int K){ return ty==12?(size_t)K/256*144:ty==13?(size_t)K/256*176:(size_t)K/256*210; }
int main(int argc,char**argv){
  if(argc<9) return 2; const char*img=argv[1],*wd=argv[2],*dd=argv[3],*rf=argv[4]; int L=atoi(argv[5]),nt=atoi(argv[6]),tgu=atoi(argv[7]),tdn=atoi(argv[8]),iters=argc>9?atoi(argv[9]):0; char nm[256];
  size_t ng,nu,nd,nsg,nsu,nsd,nr,ngs;
  #define LD(var,suffix,n) snprintf(nm,sizeof nm,"blk.%d.%s.bin",L,suffix); uint8_t*var=rd(wd,nm,&n);
  LD(wg,"ffn_gate_exps.weight",ng) LD(wu,"ffn_up_exps.weight",nu) LD(wdn,"ffn_down_exps.weight",nd) LD(wsg,"ffn_gate_shexp.weight",nsg) LD(wsu,"ffn_up_shexp.weight",nsu) LD(wsd,"ffn_down_shexp.weight",nsd)
  LD(wr,"ffn_gate_inp.weight",nr) LD(wgs,"ffn_gate_inp_shexp.weight",ngs)
  uint8_t*gu=malloc(ng+nu); memcpy(gu,wg,ng); memcpy(gu+ng,wu,nu);                                  /* gate then up: one allocation, matrix stride = ng */
  if(tdn==14){ uint8_t*t=malloc(nd); q6k_repack_units(t,wdn,nd/1680); wdn=t; }
  uint8_t*sgu=malloc(nsg+nsu),*psgu=malloc(nsg+nsu),*psd=malloc(nsd); memcpy(sgu,wsg,nsg); memcpy(sgu+nsg,wsu,nsu); q8_0_repack_units(psgu,sgu,(nsg+nsu)/272); q8_0_repack_units(psd,wsd,nsd/272);
  float*rt=malloc(nr+ngs); memcpy(rt,wr,nr); memcpy((uint8_t*)rt+nr,wgs,ngs);                       /* router rows 0..255, shared gate row 256 */
  snprintf(nm,sizeof nm,"hc_mixed-%d.1.f32",L); float*hm=rd(dd,nm,0); size_t rn; double*ref=rd(".",rf,&rn);
  CHECK(kuInit(0)); CUdevice dev; CHECK(kuDeviceGet(&dev,0)); CUcontext ctx; CHECK(kuCtxCreate(&ctx,0,dev)); CUmodule mod; CHECK(kuModuleLoad(&mod,img));
  CUfunction fr,ft,fgu,fsg,fa,fd,fc; CHECK(kuModuleGetFunction(&fr,mod,"gemv")); CHECK(kuModuleGetFunction(&ft,mod,"router_topk")); CHECK(kuModuleGetFunction(&fgu,mod,kname(tgu))); CHECK(kuModuleGetFunction(&fsg,mod,"q8_0p_gemv"));
  CHECK(kuModuleGetFunction(&fa,mod,"moe_act")); CHECK(kuModuleGetFunction(&fd,mod,kdn(tdn))); CHECK(kuModuleGetFunction(&fc,mod,"moe_combine"));
  CUdeviceptr dGU,dD,dSGU,dSD,dR,dx,dlg,did,dw,dgu,dsgu,dhh,dy,dout,dpad;
  CHECK(kuMemAlloc(&dGU,ng+nu)); CHECK(kuMemAlloc(&dD,nd)); CHECK(kuMemAlloc(&dSGU,nsg+nsu)); CHECK(kuMemAlloc(&dSD,nsd)); CHECK(kuMemAlloc(&dR,nr+ngs)); CHECK(kuMemAlloc(&dx,E*4)); CHECK(kuMemAlloc(&dlg,260*4));
  CHECK(kuMemAlloc(&did,64)); CHECK(kuMemAlloc(&dw,64)); CHECK(kuMemAlloc(&dgu,2*NU*FF*4)); CHECK(kuMemAlloc(&dsgu,2*FF*4)); CHECK(kuMemAlloc(&dhh,9*FF*4)); CHECK(kuMemAlloc(&dy,9*E*4)); CHECK(kuMemAlloc(&dout,E*4)); CHECK(kuMemAlloc(&dpad,64));
  CHECK(kuMemcpyHtoD(dGU,gu,ng+nu)); CHECK(kuMemcpyHtoD(dD,wdn,nd)); CHECK(kuMemcpyHtoD(dSGU,psgu,nsg+nsu)); CHECK(kuMemcpyHtoD(dSD,psd,nsd)); CHECK(kuMemcpyHtoD(dR,rt,nr+ngs));
  int N=257,K=E,ne=256,nuse=NU,nrm=1,z=0,rpe1=FF,K1=E,rpe2=E,K2=FF,xs0=0,xs1=FF,ns=NU,sgrows=2*FF,sdrows=E,sdK=FF,sgK=E,shoff=256; float sc1=1.0f;
  size_t eb1=(size_t)FF*rowb(tgu,E), eb2=(size_t)E*rowb(tdn,FF);
  int es1=(int)(eb1/16), es2=tdn==14?(int)(E*(FF/256)):(int)(eb2/16), mstride=(int)(ng/16); CUdeviceptr nul=0, dhh8=dhh+(size_t)NU*FF*4, dy8=dy+(size_t)NU*E*4;
  unsigned g1=(NU*2*FF+rpwof(tgu)-1)/rpwof(tgu), g2=(NU*E+rpwdn(tdn)-1)/rpwdn(tdn);
  void*a_r[]={&dR,&dx,&nul,&dlg,&N,&K}; void*a_t[]={&dlg,&did,&dw,&dpad,&ne,&nuse,&nrm,&z,&z,&sc1};
  void*a_gu[]={&dGU,&did,&dx,&dgu,&rpe1,&K1,&es1,&xs0,&ns,&mstride}; void*a_sg[]={&dSGU,&dx,&dsgu,&sgrows,&sgK};
  void*a_a[]={&dgu,&dw,&dsgu,&dhh,&z,&z,&z,&z,&z,&sc1}; void*a_d[]={&dD,&did,&dhh,&dy,&rpe2,&K2,&es2,&xs1,&ns,&z}; void*a_sd[]={&dSD,&dhh8,&dy8,&sdrows,&sdK};
  void*a_c[]={&dy,&dlg,&dout,&dpad,&shoff,&z,&z,&z,&z,&sc1};
  double wmo=0,rmo=0; int idbad=0; double wwt=0; float*out=malloc(E*4); int ids[NU]; float wt[NU];
  const size_t stride=NU*2+2*E;
  for(int t=0;t<nt;t++){
    CHECK(kuMemcpyHtoD(dx,hm+(size_t)t*E,E*4));
    CHECK(kuLaunchKernel(fr,257,1,1,32,1,1,0,NULL,a_r,NULL)); CHECK(kuLaunchKernel(ft,1,1,1,64,1,1,0,NULL,a_t,NULL));
    CHECK(kuLaunchKernel(fgu,g1,1,1,64,1,1,0,NULL,a_gu,NULL)); CHECK(kuLaunchKernel(fsg,(sgrows+31)/32,1,1,128,1,1,0,NULL,a_sg,NULL));
    CHECK(kuLaunchKernel(fa,72,1,1,64,1,1,0,NULL,a_a,NULL));
    CHECK(kuLaunchKernel(fd,g2,1,1,128,1,1,0,NULL,a_d,NULL)); CHECK(kuLaunchKernel(fsg,(sdrows+31)/32,1,1,128,1,1,0,NULL,a_sd,NULL));
    CHECK(kuLaunchKernel(fc,32,1,1,64,1,1,0,NULL,a_c,NULL)); CHECK(kuCtxSynchronize());
    CHECK(kuMemcpyDtoH(out,dout,E*4)); CHECK(kuMemcpyDtoH(ids,did,NU*4)); CHECK(kuMemcpyDtoH(wt,dw,NU*4));
    const double*r=ref+(size_t)t*stride;
    for(int s=0;s<NU;s++){ if(ids[s]!=(int)r[s]) idbad++; double d=fabs(wt[s]-r[NU+s]); if(d>wwt) wwt=d; }
    for(int i=0;i<E;i++){ double rv=r[2*NU+i]+r[2*NU+E+i]; double d=fabs(out[i]-rv); if(d>wmo)wmo=d; if(fabs(rv)>rmo)rmo=fabs(rv); }
  }
  int ok=idbad==0 && wwt<1e-5 && wmo<3e-5*rmo+1e-7;
  printf("moe_test layer %d ntok=%d (%s gate/up, %s down): router ids mismatches %d, weight max|d| %.2e; ffn out max|d| %.3e (max %.3e) -> %s\n",L,nt,kname(tgu),kdn(tdn),idbad,wwt,wmo,rmo,ok?"PASS":"FAIL");
  if(iters){ /* timing with cold weights is dominated by the expert reads: ids change per token in the real engine; here the same 8 experts repeat -> warm; report anyway */
    for(int i=0;i<iters;i++){ CHECK(kuLaunchKernel(fr,257,1,1,32,1,1,0,NULL,a_r,NULL)); CHECK(kuLaunchKernel(ft,1,1,1,64,1,1,0,NULL,a_t,NULL)); CHECK(kuLaunchKernel(fgu,g1,1,1,64,1,1,0,NULL,a_gu,NULL)); CHECK(kuLaunchKernel(fsg,(sgrows+31)/32,1,1,128,1,1,0,NULL,a_sg,NULL));
      CHECK(kuLaunchKernel(fa,72,1,1,64,1,1,0,NULL,a_a,NULL)); CHECK(kuLaunchKernel(fd,g2,1,1,128,1,1,0,NULL,a_d,NULL)); CHECK(kuLaunchKernel(fsg,(sdrows+31)/32,1,1,128,1,1,0,NULL,a_sd,NULL)); CHECK(kuLaunchKernel(fc,32,1,1,64,1,1,0,NULL,a_c,NULL)); } }
  CHECK(kuCtxSynchronize()); CHECK(kuCtxDestroy(ctx)); return ok?0:1; }
