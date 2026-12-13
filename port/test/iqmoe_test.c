/* iqmoe_test: expert-indexed IQ GEMV (gen_iq_moe.py kernels) vs a double-precision CPU reference that dequantizes with llama.cpp's own
 * ggml to_float (libggml-base of build-llama-cpu).  Random blocks (any grid index is valid), random fp16 block scales.
 * usage: iqmoe_test IMAGE.q8b TYPE(17 iq2_xs,18 iq3_xxs,21 iq3_s,22 iq2_s,23 iq4_xs) RPE K NEXPERTS NSLOTS XSHARED FUSE [ITERS] [WG]
 *   gate+up: RPE 512 K 2048 XSHARED 1 FUSE 1;  down: RPE 2048 K 512 XSHARED 0 FUSE 0.  Env IQ_R / IQ_TH = the image's R / TH (4 / 128). */
#include <kuda.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include "iq_repack.h"
#include "ggml.h"
#define CHECK(c) do{ CUresult r_=(c); if(r_){ const char*s_=0; kuGetErrorString(r_,&s_); fprintf(stderr,"%s:%d %s (%d)\n",__FILE__,__LINE__,s_?s_:"err",r_); return 1; } }while(0)
static uint32_t rs = 987654321; static uint32_t rnd(void){ rs ^= rs << 13; rs ^= rs >> 17; rs ^= rs << 5; return rs; }
static double now(void){ struct timespec t; clock_gettime(CLOCK_MONOTONIC,&t); return t.tv_sec+t.tv_nsec*1e-9; }
static const char*kn(int t){ switch(t){ case 17: return "iq2_xs_moe_gemv"; case 18: return "iq3_xxs_moe_gemv"; case 21: return "iq3_s_moe_gemv"; case 22: return "iq2_s_moe_gemv"; case 23: return "iq4_xs_moe_gemv"; } return 0; }
int main(int argc,char**argv){
  if(argc<9){ fprintf(stderr,"usage: see source\n"); return 2; }
  int type=atoi(argv[2]); unsigned rpe=atoi(argv[3]),K=atoi(argv[4]),NE=atoi(argv[5]),ns=atoi(argv[6]); int xshared=atoi(argv[7]),fuse=atoi(argv[8]); int iters=argc>9?atoi(argv[9]):200; unsigned WG=argc>10?atoi(argv[10]):96;
  int R=getenv("IQ_R")?atoi(getenv("IQ_R")):4, TH=getenv("IQ_TH")?atoi(getenv("IQ_TH")):128, SUB=getenv("IQ_SUB")?atoi(getenv("IQ_SUB")):1;
  if(!iq_is(type)||!kn(type)){ fprintf(stderr,"type %d?\n",type); return 2; } int BS=iq_bs(type);
  unsigned lpr=K/32/SUB, rpg=getenv("IQ_V1")?R*TH/lpr:R*(TH/(K/32<32?K/32:32));   /* v2: groups of min(32, K/32) lanes own R rows */ if(K%256||lpr<1||TH%lpr||rpe%rpg||((size_t)rpe*K/256)%8){ fprintf(stderr,"invalid shape for R %d TH %d\n",R,TH); return 2; }
  size_t bpr=K/256, rowb=bpr*BS, ebytes=(size_t)rpe*rowb, mbytes=ebytes*NE, nmat=fuse?2:1, wbytes=mbytes*nmat;
  uint8_t*w=malloc(wbytes); for(size_t i=0;i<wbytes;i++) w[i]=(uint8_t)rnd();
  for(size_t b=0;b<wbytes/BS;b++){ uint8_t*p=w+b*BS; ggml_fp16_t d=ggml_fp32_to_fp16((type==23?0.002f:0.01f)*(0.5f+(rnd()%1000)/1000.0f)); memcpy(p,&d,2); }
  int ids[16]; for(unsigned s=0;s<ns;s++) ids[s]=(int)(rnd()%NE);
  size_t xn=xshared?K:(size_t)K*ns; float*x=malloc(xn*4); for(size_t i=0;i<xn;i++) x[i]=((int)(rnd()%2001)-1000)*0.001f;
  /* sums of the 16-chunks as q8_quant.comp writes them (words 72+) */
  /* int8 records as q8_quant.comp: per 256 values 88 words (64 words int8, 8 fp32 scales, 16 sums unused here); the reference uses the dequantized x */
  size_t nvec=xshared?1:ns, rw=(size_t)K/256*88; uint32_t*xq=calloc(nvec*rw,4); float*xf=malloc(xn*4);
  for(size_t v=0;v<nvec;v++) for(size_t b=0;b<K/32;b++){ const float*s=x+v*K+b*32; float am=0; for(int i=0;i<32;i++) am=fmaxf(am,fabsf(s[i])); float d=am/127.0f,id=d>0?1.0f/d:0;
    uint32_t*rec=xq+v*rw+(b/8)*88; uint8_t*q8=(uint8_t*)(rec+(b%8)*8); for(int i=0;i<32;i++){ float t=s[i]*id; int q=(int)(t<0?-floorf(-t+0.5f):floorf(t+0.5f)); q8[i]=(uint8_t)(int8_t)q; xf[v*K+b*32+i]=d*q; } memcpy(rec+64+(b%8),&d,4); int s0=0,s1=0; for(int i=0;i<16;i++){ s0+=(int8_t)q8[i]; s1+=(int8_t)q8[16+i]; } rec[72+2*(b%8)]=(uint32_t)s0; rec[73+2*(b%8)]=(uint32_t)s1; }
  memcpy(x,xf,xn*4);
  const struct ggml_type_traits*tt=ggml_get_type_traits((enum ggml_type)type); float*row=malloc(K*4);
  size_t nout=(size_t)ns*rpe*nmat; float*y=calloc(nout,4); double*ref=malloc(nout*8); double maxref=0;
  for(unsigned vs=0;vs<ns*nmat;vs++) for(unsigned r=0;r<rpe;r++){ unsigned s=vs%ns, mt=vs/ns; const float*xs=x+(xshared?0:(size_t)s*K);
    tt->to_float(w+mt*mbytes+(size_t)ids[s]*ebytes+(size_t)r*rowb,row,K); double acc=0; for(unsigned i=0;i<K;i++) acc+=(double)row[i]*xs[i];
    ref[(size_t)vs*rpe+r]=acc; if(fabs(acc)>maxref) maxref=fabs(acc); }
  size_t tb=iq_tbl_bytes(type), dwb=iq_dev_bytes(type,wbytes); uint8_t*dev=malloc(tb+dwb); memset(dev,0,tb); iq_table(type,dev); iq_repack_units(type,dev+tb,w,wbytes/(8*(size_t)BS));
  CHECK(kuInit(0)); CUdevice dv; CHECK(kuDeviceGet(&dv,0)); CUcontext ctx; CHECK(kuCtxCreate(&ctx,0,dv)); CUmodule mod; CHECK(kuModuleLoad(&mod,argv[1]));
  CUfunction fn; CHECK(kuModuleGetFunction(&fn,mod,kn(type)));
  CUdeviceptr dw,di,dx,dy; CHECK(kuMemAlloc(&dw,tb+dwb)); CHECK(kuMemAlloc(&di,64)); CHECK(kuMemAlloc(&dx,nvec*rw*4)); CHECK(kuMemAlloc(&dy,nout*4));
  CHECK(kuMemcpyHtoD(dw,dev,tb+dwb)); CHECK(kuMemcpyHtoD(di,ids,ns*4)); CHECK(kuMemcpyHtoD(dx,xq,nvec*rw*4)); CHECK(kuMemsetD8(dy,0,nout*4));
  int p_rpe=rpe,p_K=K,p_es=(int)(iq_dev_bytes(type,ebytes)/16),p_xs=xshared?0:(int)rw,p_ns=ns,p_ms=fuse?(int)(iq_dev_bytes(type,mbytes)/16):0; void*args[]={&dw,&di,&dx,&dy,&p_rpe,&p_K,&p_es,&p_xs,&p_ns,&p_ms};
  unsigned groups=(unsigned)((nout+rpg-1)/rpg); if(groups>WG) groups=WG;
  CHECK(kuLaunchKernel(fn,groups,1,1,TH,1,1,0,NULL,args,NULL)); CHECK(kuCtxSynchronize()); CHECK(kuMemcpyDtoH(y,dy,nout*4));
  double maxerr=0; size_t worst=0; for(size_t i=0;i<nout;i++){ double e=fabs(y[i]-ref[i]); if(!(e<=maxerr)){maxerr=e;worst=i;} }
  int ok=maxerr/maxref<2e-5;
  printf("%s rpe=%u K=%u E=%u slots=%u xshared=%d fuse=%d R=%d TH=%d WG=%u: max|err|=%.3e (idx %zu ref %.5f got %.5f) rel %.2e -> %s\n",kn(type),rpe,K,NE,ns,xshared,fuse,R,TH,groups,maxerr,worst,ref[worst],y[worst],maxerr/maxref,ok?"PASS":"FAIL");
  if((ok||getenv("IQ_TIME_ANYWAY"))&&iters>0){ double t0=now(); for(int i=0;i<iters;i++) CHECK(kuLaunchKernel(fn,groups,1,1,TH,1,1,0,NULL,args,NULL)); CHECK(kuCtxSynchronize()); double dt=(now()-t0)/iters;
    double mb=(double)ns*nmat*rpe*rowb; printf("  %.1f us per launch, %.2f MB of selected experts -> %.1f GB/s (wall, incl. launch)\n",dt*1e6,mb/1e6,mb/dt/1e9); }
  CHECK(kuCtxDestroy(ctx)); return ok?0:1; }
