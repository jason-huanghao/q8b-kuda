// fp64 CPU reference of one qwen4exp MoE FFN block (router softmax top-8 + norm, 8 routed experts, gated shared expert), token by token,
// compared against llama.cpp dumps. Weights are the raw GGUF bytes (moe/ref/extract_weights.py).
// usage: moe_ref WDIR DUMPDIR LAYER NTOK GATEUP_TYPE DOWN_TYPE    (types: ggml ids 12=Q4_K 13=Q5_K 14=Q6_K);  MOE_OUT=file writes ids, weights, moe_out, shexp_gated (doubles)
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdint.h>
#define E 2048
#define NE 256
#define NU 8
#define FF 512
static float h2f(uint16_t h){ uint32_t s=(h>>15)&1,e=(h>>10)&31,m=h&1023; float v; if(!e) v=ldexpf((float)m,-24); else if(e==31) v=m?NAN:INFINITY; else v=ldexpf((float)(m+1024),(int)e-25); return s?-v:v; }
static void*rd(const char*dir,const char*name,size_t*n){ char p[512]; snprintf(p,sizeof p,"%s/%s",dir,name); FILE*f=fopen(p,"rb"); if(!f){fprintf(stderr,"cannot open %s\n",p);exit(2);} fseek(f,0,SEEK_END); long sz=ftell(f); fseek(f,0,SEEK_SET); void*b=malloc(sz); if(fread(b,1,sz,f)!=(size_t)sz) exit(3); fclose(f); if(n)*n=sz; return b; }
static void smin(int j,const uint8_t*q,int*d,int*m){ if(j<4){*d=q[j]&63;*m=q[j+4]&63;} else {*d=(q[j+4]&15)|((q[j-4]>>6)<<4);*m=(q[j+4]>>4)|((q[j]>>6)<<4);} }
// dequantize one row of K weights (K multiple of 256, or 32 for Q8_0) of type ty at p
static void deqrow(int ty,const uint8_t*p,int K,double*y){
  if(ty==8){ for(int b=0;b<K/32;b++){ const uint8_t*q=p+b*34; uint16_t h; memcpy(&h,q,2); double d=h2f(h); for(int j=0;j<32;j++) y[b*32+j]=d*(int8_t)q[2+j]; } return; }
  for(int b=0;b<K/256;b++){ double*o=y+b*256;
    if(ty==12||ty==13){ int bs=ty==12?144:176; const uint8_t*q=p+b*bs; uint16_t hd,hm; memcpy(&hd,q,2); memcpy(&hm,q+2,2); double d=h2f(hd),dm=h2f(hm); const uint8_t*sc=q+4,*qh=q+16,*qs=q+(ty==12?16:48);
      for(int g=0;g<4;g++){ int s0,m0,s1,m1; smin(2*g,sc,&s0,&m0); smin(2*g+1,sc,&s1,&m1);
        for(int l=0;l<32;l++){ int v=qs[32*g+l]; int lo=(v&15)+(ty==13?16*((qh[l]>>(2*g))&1):0), hi=(v>>4)+(ty==13?16*((qh[l]>>(2*g+1))&1):0); o[64*g+l]=d*s0*lo-dm*m0; o[64*g+32+l]=d*s1*hi-dm*m1; } } }
    else { const uint8_t*q=p+b*210; const uint8_t*ql=q,*qh=q+128; const int8_t*sc=(const int8_t*)(q+192); uint16_t hd; memcpy(&hd,q+208,2); double d=h2f(hd);
      for(int n=0;n<2;n++){ for(int l=0;l<32;l++){ int is=l/16; int q1=((ql[l]&15)|(((qh[l]>>0)&3)<<4))-32, q2=((ql[l+32]&15)|(((qh[l]>>2)&3)<<4))-32, q3=((ql[l]>>4)|(((qh[l]>>4)&3)<<4))-32, q4=((ql[l+32]>>4)|(((qh[l]>>6)&3)<<4))-32;
          o[n*128+l]=d*sc[is]*q1; o[n*128+l+32]=d*sc[is+2]*q2; o[n*128+l+64]=d*sc[is+4]*q3; o[n*128+l+96]=d*sc[is+6]*q4; } ql+=64; qh+=32; sc+=8; } } } }
static size_t rowbytes(int ty,int K){ return ty==8?(size_t)K/32*34: ty==12?(size_t)K/256*144: ty==13?(size_t)K/256*176:(size_t)K/256*210; }
static double sig(double x){ return 1/(1+exp(-x)); }
static double dotv(const double*a,const double*b,int n){ double s=0; for(int i=0;i<n;i++) s+=a[i]*b[i]; return s; }
static double worst[8],refmax[8]; static const char*names[8]; static int nn=0;
static void cmp(const char*nm,const double*a,const float*ref,long n){ int id=-1; for(int i=0;i<nn;i++) if(!strcmp(names[i],nm)) id=i; if(id<0){ id=nn++; names[id]=nm; worst[id]=0; refmax[id]=0; } for(long i=0;i<n;i++){ double d=fabs(a[i]-ref[i]); if(d>worst[id]) worst[id]=d; if(fabs(ref[i])>refmax[id]) refmax[id]=fabs(ref[i]); } }
int main(int argc,char**argv){
  if(argc<7) return 1; const char*wd=argv[1],*dd=argv[2]; int L=atoi(argv[3]),nt=atoi(argv[4]),tgu=atoi(argv[5]),tdn=atoi(argv[6]); char nm[256],fn[128];
  #define LD(var,suffix) snprintf(nm,sizeof nm,"blk.%d.%s.bin",L,suffix); uint8_t*var=rd(wd,nm,0);
  LD(wg,"ffn_gate_exps.weight") LD(wu,"ffn_up_exps.weight") LD(wdn,"ffn_down_exps.weight") LD(wsg,"ffn_gate_shexp.weight") LD(wsu,"ffn_up_shexp.weight") LD(wsd,"ffn_down_shexp.weight")
  snprintf(nm,sizeof nm,"blk.%d.ffn_gate_inp.weight.bin",L); float*wr=rd(wd,nm,0); snprintf(nm,sizeof nm,"blk.%d.ffn_gate_inp_shexp.weight.bin",L); float*wgs=rd(wd,nm,0);
  snprintf(fn,sizeof fn,"hc_mixed-%d.1.f32",L); float*hm=rd(dd,fn,0); snprintf(fn,sizeof fn,"ffn_moe_topk-%d.0.f32",L); float*d_ids=rd(dd,fn,0); snprintf(fn,sizeof fn,"ffn_moe_weights_norm-%d.0.f32",L); float*d_w=rd(dd,fn,0);
  snprintf(fn,sizeof fn,"ffn_moe_out-%d.0.f32",L); float*d_mo=rd(dd,fn,0); snprintf(fn,sizeof fn,"ffn_shexp_gated-%d.0.f32",L); float*d_sg=rd(dd,fn,0); snprintf(fn,sizeof fn,"ffn_moe_logits-%d.0.f32",L); float*d_lg=rd(dd,fn,0);
  size_t rg=rowbytes(tgu,E), rd_=rowbytes(tdn,FF); size_t eg=rg*FF, ed=rd_*E;
  double*out=malloc(8*(size_t)nt*(NU*2+2*E)); static double x[E],lg[NE],pr[NE],row[E],hh[FF],g[FF],u[FF],mo[E],sh[E],yo[E];
  int ok_ids=1;
  for(int t=0;t<nt;t++){
    for(int i=0;i<E;i++) x[i]=hm[(size_t)t*E+i];
    double mx=-1e300; for(int e=0;e<NE;e++){ double a=0; for(int k=0;k<E;k++) a+=(double)wr[(size_t)e*E+k]*x[k]; lg[e]=a; if(a>mx) mx=a; } double s=0; for(int e=0;e<NE;e++){ pr[e]=exp(lg[e]-mx); s+=pr[e]; } for(int e=0;e<NE;e++) pr[e]/=s;
    cmp("router_logits",lg,d_lg+(size_t)t*NE,NE);
    int ids[NU]; double wt[NU],ws=0; char used[NE]={0}; for(int r=0;r<NU;r++){ int b=-1; for(int e=0;e<NE;e++) if(!used[e]&&(b<0||pr[e]>pr[b])) b=e; used[b]=1; ids[r]=b; wt[r]=pr[b]; ws+=wt[r]; } if(ws<6.103515625e-5) ws=6.103515625e-5; for(int r=0;r<NU;r++) wt[r]/=ws;
    for(int r=0;r<NU;r++) if((int)d_ids[(size_t)t*NU+r]!=ids[r]){ /* order of equal-weight ties aside, compare as sets below */ }
    for(int r=0;r<NU;r++){ int f=0; for(int q=0;q<NU;q++) if((int)d_ids[(size_t)t*NU+q]==ids[r]) f=1; if(!f) ok_ids=0; }
    memset(mo,0,sizeof mo);
    for(int r=0;r<NU;r++){ int e=ids[r];
      for(int i=0;i<FF;i++){ deqrow(tgu,wg+e*eg+i*rg,E,row); g[i]=dotv(row,x,E); deqrow(tgu,wu+e*eg+i*rg,E,row); u[i]=dotv(row,x,E); hh[i]=g[i]/(1+exp(-g[i]))*u[i]; }
      for(int o=0;o<E;o++){ deqrow(tdn,wdn+e*ed+o*rd_,FF,row); mo[o]+=wt[r]*dotv(row,hh,FF); } }
    cmp("ffn_moe_out",mo,d_mo+(size_t)t*E,E);
    for(int i=0;i<FF;i++){ deqrow(8,wsg+i*rowbytes(8,E),E,row); g[i]=dotv(row,x,E); deqrow(8,wsu+i*rowbytes(8,E),E,row); u[i]=dotv(row,x,E); hh[i]=g[i]/(1+exp(-g[i]))*u[i]; }
    double sgate=0; for(int k=0;k<E;k++) sgate+=(double)wgs[k]*x[k]; double sgs=sig(sgate);
    for(int o=0;o<E;o++){ deqrow(8,wsd+o*rowbytes(8,FF),FF,row); sh[o]=sgs*dotv(row,hh,FF); }
    cmp("shexp_gated",sh,d_sg+(size_t)t*E,E);
    double*po=out+(size_t)t*(NU*2+2*E); for(int r=0;r<NU;r++){ po[r]=ids[r]; po[NU+r]=wt[r]; } memcpy(po+2*NU,mo,8*E); memcpy(po+2*NU+E,sh,8*E);
  }
  if(getenv("MOE_OUT")){ FILE*f=fopen(getenv("MOE_OUT"),"wb"); fwrite(out,8,(size_t)nt*(NU*2+2*E),f); fclose(f); }
  printf("expert id sets match llama.cpp: %s\n",ok_ids?"yes":"NO");
  for(int i=0;i<nn;i++) if(refmax[i]>0) printf("%-14s max|d|=%.3e  max|ref|=%.3e  rel=%.2e\n",names[i],worst[i],refmax[i],worst[i]/refmax[i]);
  return 0; }
