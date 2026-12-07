/* q4kmoe_test: expert-indexed Q4_K GEMV (q4k_moe_gemv) vs a double-precision CPU reference.
 * env KNAME = kernel name (default q4k_moe_gemv / q5k_moe_gemv), Q4K_BP = its lane groups per row (bpN of gen_q4k_moe.py, default 2).
 * usage: q4kmoe_test IMAGE.q8b RPE K NEXPERTS NSLOTS XSHARED(1=gate/up shared x, 0=per-slot x as for down) [ITERS] [R TH] [FUSE=0 single | 1 two virtual slots per matrix pair (q?k_moe_gemv) | 2 pair kernel (q?k_moe_gemv_gu); old text:  second matrix ("up") right after the first, both computed in one dispatch] */
#include <kuda.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#define CHECK(c) do{ CUresult r_=(c); if(r_){ const char*s_=0; kuGetErrorString(r_,&s_); fprintf(stderr,"%s:%d %s (%d)\n",__FILE__,__LINE__,s_?s_:"err",r_); return 1; } }while(0)
static uint32_t rs = 987654321; static uint32_t rnd(void){ rs ^= rs << 13; rs ^= rs >> 17; rs ^= rs << 5; return rs; }
static float h2f(uint16_t h){ uint32_t s=(h>>15)&1,e=(h>>10)&31,m=h&1023; float f; if(!e) f=ldexpf((float)m,-24); else f=ldexpf((float)(m|1024),(int)e-25); return s?-f:f; }
static uint16_t f2h(float f){ int e; float m=frexpf(f,&e); int he=e-1+15; uint32_t mant=(uint32_t)lrintf((fabsf(m)*2-1)*1024); if(mant==1024){mant=0;he++;} return (uint16_t)((f<0?0x8000:0)|(he<<10)|mant); }
static void scale_min(int j,const uint8_t*q,int*d,int*m){ if(j<4){*d=q[j]&63;*m=q[j+4]&63;} else {*d=(q[j+4]&15)|((q[j-4]>>6)<<4);*m=(q[j+4]>>4)|((q[j]>>6)<<4);} }
int main(int argc,char**argv){
  if(argc<7) return 2; unsigned rpe=atoi(argv[2]),K=atoi(argv[3]),E=atoi(argv[4]),ns=atoi(argv[5]); int xshared=atoi(argv[6]); int iters=argc>7?atoi(argv[7]):200; int R=argc>8?atoi(argv[8]):2, TH=argc>9?atoi(argv[9]):128; int fuse=argc>10?atoi(argv[10]):0; int q5=argc>11&&!strcmp(argv[11],"q5"); size_t BSZ=q5?176:144; const char*kname=getenv("KNAME")?getenv("KNAME"):q5?(fuse==2?"q5k_moe_gemv_gu":"q5k_moe_gemv"):(fuse==2?"q4k_moe_gemv_gu":"q4k_moe_gemv");
  if(R<1||TH%16||rpe%R||K%256){ fprintf(stderr,"invalid config: need rpe%%R==0, TH%%16==0, K%%256==0 (invalid configs hang the GPU)\n"); return 2; }
  size_t nb=K/256, rowb=nb*BSZ, ebytes=(size_t)rpe*rowb, mbytes=ebytes*E, nmat=fuse?2:1, wbytes=mbytes*nmat;
  uint8_t*w=malloc(wbytes); for(size_t i=0;i<wbytes;i++) w[i]=(uint8_t)rnd();
  for(size_t b=0;b<wbytes/BSZ;b++){ uint8_t*p=w+b*BSZ; uint16_t d=f2h(0.0005f+0.00002f*(rnd()%100)), dm=f2h(0.0003f+0.00002f*(rnd()%100)); memcpy(p,&d,2); memcpy(p+2,&dm,2); }
  int ids[16]; for(unsigned s=0;s<ns;s++) ids[s]=(int)(rnd()%E);
  size_t xn=xshared?K:(size_t)K*ns; float*x=malloc(xn*4); for(size_t i=0;i<xn;i++) x[i]=((int)(rnd()%2001)-1000)*0.001f;
  size_t nout=(size_t)ns*rpe*nmat; float*y=calloc(nout,4); double*ref=malloc(nout*8); double maxref=0;
  for(unsigned vs=0;vs<ns*nmat;vs++) for(unsigned r=0;r<rpe;r++){ unsigned s=vs%ns, mt=vs/ns; double acc=0; const float*xs=x+(xshared?0:(size_t)s*K);
    for(size_t b=0;b<nb;b++){ const uint8_t*p=w+mt*mbytes+(size_t)ids[s]*ebytes+(size_t)r*rowb+b*BSZ; uint16_t hd,hm; memcpy(&hd,p,2); memcpy(&hm,p+2,2); double d=h2f(hd),dm=h2f(hm); const uint8_t*sc=p+4,*qh=p+16,*qs=p+(q5?48:16);
      for(int g=0;g<4;g++){ int s0,m0,s1,m1; scale_min(2*g,sc,&s0,&m0); scale_min(2*g+1,sc,&s1,&m1);
        for(int l=0;l<32;l++){ int q=qs[32*g+l]; int lo=(q&15)+(q5?16*((qh[l]>>(2*g))&1):0), hi=(q>>4)+(q5?16*((qh[l]>>(2*g+1))&1):0); acc+= (d*s0*lo-dm*m0)*xs[b*256+64*g+l]; acc+=(d*s1*hi-dm*m1)*xs[b*256+64*g+32+l]; } } }
    ref[(size_t)vs*rpe+r]=acc; if(fabs(acc)>maxref) maxref=fabs(acc); }
  CHECK(kuInit(0)); CUdevice dev; CHECK(kuDeviceGet(&dev,0)); CUcontext ctx; CHECK(kuCtxCreate(&ctx,0,dev)); CUmodule mod; CHECK(kuModuleLoad(&mod,argv[1]));
  CUfunction fn; CHECK(kuModuleGetFunction(&fn,mod,kname));
  CUdeviceptr dw,di,dx,dy; CHECK(kuMemAlloc(&dw,wbytes)); CHECK(kuMemAlloc(&di,64)); CHECK(kuMemAlloc(&dx,xn*4)); CHECK(kuMemAlloc(&dy,nout*4));
  CHECK(kuMemcpyHtoD(dw,w,wbytes)); CHECK(kuMemcpyHtoD(di,ids,ns*4)); CHECK(kuMemcpyHtoD(dx,x,xn*4));
  int p_rpe=rpe,p_K=K,p_es=(int)(ebytes/16),p_xs=xshared?0:(int)K,p_ns=ns,p_unused=fuse?(int)(mbytes/16):0; void*args[]={&dw,&di,&dx,&dy,&p_rpe,&p_K,&p_es,&p_xs,&p_ns,&p_unused};
  int BP=getenv("Q4K_BP")?atoi(getenv("Q4K_BP")):2; unsigned rpw=TH/(8*BP)*R, groups=(ns*(fuse==2?1:nmat)*rpe+rpw-1)/rpw;
  CHECK(kuLaunchKernel(fn,groups,1,1,TH,1,1,0,NULL,args,NULL)); CHECK(kuCtxSynchronize()); CHECK(kuMemcpyDtoH(y,dy,nout*4));
  double maxerr=0; size_t worst=0; for(size_t i=0;i<nout;i++){ double e=fabs(y[i]-ref[i]); if(e>maxerr){maxerr=e;worst=i;} }
  printf("%s rpe=%u K=%u E=%u slots=%u xshared=%d fuse=%d R=%d TH=%d: max|err|=%.3e (idx %zu ref %.4f got %.4f) rel %.2e -> %s\n",kname,rpe,K,E,ns,xshared,fuse,R,TH,maxerr,worst,ref[worst],y[worst],maxerr/maxref,maxerr/maxref<2e-5?"PASS":"FAIL");
  for(int i=0;i<iters;i++) CHECK(kuLaunchKernel(fn,groups,1,1,TH,1,1,0,NULL,args,NULL)); CHECK(kuCtxSynchronize());
  printf("bytes read per launch %.2f MB (selected experts)\n",(double)ns*nmat*rpe*rowb/1e6);
  CHECK(kuCtxDestroy(ctx)); return maxerr/maxref<2e-5?0:1; }
