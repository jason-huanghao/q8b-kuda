/* router_test: MoE router = existing F32 `gemv` (logits = Wr[E,K] . x) followed by `router_topk` (softmax, top-n, normalized weights),
 * checked against a double-precision CPU reference.  usage: router_test IMAGE.q8b [E=256 K=2048 NUSED=8 NORM=1 SCALE=1.0 ITERS=200 TRIALS=20] */
#include <kuda.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#define CHECK(c) do{ CUresult r_=(c); if(r_){ const char*s_=0; kuGetErrorString(r_,&s_); fprintf(stderr,"%s:%d %s (%d)\n",__FILE__,__LINE__,s_?s_:"err",r_); return 1; } }while(0)
static uint32_t rs = 24681357; static uint32_t rnd(void){ rs ^= rs << 13; rs ^= rs >> 17; rs ^= rs << 5; return rs; }
int main(int argc,char**argv){
  if(argc<2) return 2; int E=argc>2?atoi(argv[2]):256, K=argc>3?atoi(argv[3]):2048, NU=argc>4?atoi(argv[4]):8, NORM=argc>5?atoi(argv[5]):1; float SC=argc>6?(float)atof(argv[6]):1.0f; int iters=argc>7?atoi(argv[7]):200, trials=argc>8?atoi(argv[8]):20;
  if(E<1||E>256||NU<1||NU>16||NU>E||K%4){ fprintf(stderr,"invalid config\n"); return 2; }
  CHECK(kuInit(0)); CUdevice dev; CHECK(kuDeviceGet(&dev,0)); CUcontext ctx; CHECK(kuCtxCreate(&ctx,0,dev)); CUmodule mod; CHECK(kuModuleLoad(&mod,argv[1]));
  CUfunction fg,ft; CHECK(kuModuleGetFunction(&fg,mod,"gemv")); CHECK(kuModuleGetFunction(&ft,mod,"router_topk"));
  float*W=malloc((size_t)E*K*4),*x=malloc((size_t)K*4); CUdeviceptr dW,dx,dl,di,dwt,dpad; CHECK(kuMemAlloc(&dW,(size_t)E*K*4)); CHECK(kuMemAlloc(&dx,K*4)); CHECK(kuMemAlloc(&dl,256*4)); CHECK(kuMemAlloc(&di,64)); CHECK(kuMemAlloc(&dwt,64)); CHECK(kuMemAlloc(&dpad,64));
  int bad=0; double maxw=0; 
  for(int t=0;t<trials;t++){
    for(size_t i=0;i<(size_t)E*K;i++) W[i]=((int)(rnd()%2001)-1000)*0.001f*0.05f; for(int i=0;i<K;i++) x[i]=((int)(rnd()%2001)-1000)*0.001f;
    CHECK(kuMemcpyHtoD(dW,W,(size_t)E*K*4)); CHECK(kuMemcpyHtoD(dx,x,K*4));
    CUdeviceptr nul=0; int N=E,KK=K; void*ga[]={&dW,&dx,&nul,&dl,&N,&KK};
    CHECK(kuLaunchKernel(fg,E,1,1,32,1,1,0,NULL,ga,NULL));
    int ne=E,nu=NU,nm=NORM,z=0; float sc=SC; void*ta[]={&dl,&di,&dwt,&dpad,&ne,&nu,&nm,&z,&z,&sc};
    CHECK(kuLaunchKernel(ft,1,1,1,64,1,1,0,NULL,ta,NULL)); CHECK(kuCtxSynchronize());
    int ids[16]; float wt[16]; float lg[256]; CHECK(kuMemcpyDtoH(ids,di,NU*4)); CHECK(kuMemcpyDtoH(wt,dwt,NU*4)); CHECK(kuMemcpyDtoH(lg,dl,E*4));
    /* double reference from the GPU logits would hide a gemv error, so recompute the logits on the CPU too */
    double L[256],mx=-1e300,sum=0; for(int e=0;e<E;e++){ double a=0; for(int k=0;k<K;k++) a+=(double)W[(size_t)e*K+k]*x[k]; L[e]=a; if(a>mx) mx=a; }
    double P[256]; for(int e=0;e<E;e++){ P[e]=exp(L[e]-mx); sum+=P[e]; } for(int e=0;e<E;e++) P[e]/=sum;
    int used[256]={0}, rid[16]; double rp[16],ps=0; for(int r=0;r<NU;r++){ int b=-1; for(int e=0;e<E;e++) if(!used[e]&&(b<0||P[e]>P[b])) b=e; used[b]=1; rid[r]=b; rp[r]=P[b]; ps+=P[b]; }
    double den=NORM?(ps>6.103515625e-5?ps:6.103515625e-5):1.0; double scl=(SC!=0.0f&&SC!=1.0f)?SC:1.0;
    for(int r=0;r<NU;r++){ double rw=rp[r]/den*scl; if(ids[r]!=rid[r]){ /* a near-tie may legitimately swap; accept if probabilities agree to 1e-6 relative */ if(fabs(P[ids[r]]-rp[r])>1e-6*rp[r]){ bad++; printf("trial %d slot %d: id gpu %d ref %d\n",t,r,ids[r],rid[r]); } }
      else { double e=fabs(wt[r]-rw)/rw; if(e>maxw) maxw=e; if(e>1e-5){ bad++; printf("trial %d slot %d: weight gpu %.8f ref %.8f\n",t,r,wt[r],rw); } } }
    (void)lg;
  }
  printf("router_test E=%d K=%d used=%d norm=%d scale=%g trials=%d: max rel weight err %.2e -> %s\n",E,K,NU,NORM,SC,trials,maxw,bad?"FAIL":"PASS");
  CUdeviceptr nul=0; int N=E,KK=K; void*ga[]={&dW,&dx,&nul,&dl,&N,&KK}; int ne=E,nu=NU,nm=NORM,z=0; float sc=SC; void*ta[]={&dl,&di,&dwt,&dpad,&ne,&nu,&nm,&z,&z,&sc};
  for(int i=0;i<iters;i++){ CHECK(kuLaunchKernel(fg,E,1,1,32,1,1,0,NULL,ga,NULL)); CHECK(kuLaunchKernel(ft,1,1,1,64,1,1,0,NULL,ta,NULL)); } CHECK(kuCtxSynchronize());
  CHECK(kuCtxDestroy(ctx)); return bad?1:0; }
