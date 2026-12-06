// fp64 CPU reference of one qwen4exp QSA attention layer for contexts <= top_k (2048): every cell is selected, so QSA == dense GQA.
// 16 q heads / 2 kv heads / head dim 256, q projection carries a per-head output gate, per-head RMS q/k norm, IMRoPE (text: plain NEOX on the first 64 dims).
// usage: qsa_ref WDIR DUMPDIR LAYER NTOK   (QACT=1: emulate llama.cpp Q8_0 activation quantization; QSA_OUT=file writes the fp64 outputs)
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdint.h>
#define E 2048
#define NH 16
#define NKV 2
#define D 256
#define ROT 64
static float h2f(uint16_t h){ uint32_t s=(h>>15)&1,e=(h>>10)&31,m=h&1023; float v; if(!e) v=ldexpf((float)m,-24); else if(e==31) v=m?NAN:INFINITY; else v=ldexpf((float)(m+1024),(int)e-25); return s?-v:v; }
static float f2h2f(float v){ union{float f;uint32_t u;}c={v}; uint32_t s=c.u>>31; int e=(int)((c.u>>23)&255)-127; if(e>15) return s?-INFINITY:INFINITY; if(e<-24) return 0; double a=fabs((double)v),q=e<-14?ldexp(1,-24):ldexp(1,e-10); a=nearbyint(a/q)*q; return s?-a:a; }
static void qact(double*v,int n){ for(int b=0;b<n;b+=32){ double am=0; for(int j=0;j<32;j++) if(fabs(v[b+j])>am) am=fabs(v[b+j]); float d=am/127.0f, dh=f2h2f(d), id=d?1.0f/d:0; for(int j=0;j<32;j++) v[b+j]=nearbyintf((float)v[b+j]*id)*dh; } }
static void*rd(const char*dir,const char*name,size_t*n){ char p[512]; snprintf(p,sizeof p,"%s/%s",dir,name); FILE*f=fopen(p,"rb"); if(!f){fprintf(stderr,"cannot open %s\n",p);exit(2);} fseek(f,0,SEEK_END); long sz=ftell(f); fseek(f,0,SEEK_SET); void*b=malloc(sz); if(fread(b,1,sz,f)!=(size_t)sz) exit(3); fclose(f); if(n)*n=sz; return b; }
static double*deq8(const uint8_t*b,long rows,long cols){ double*o=malloc(sizeof(double)*rows*cols); for(long i=0;i<rows*cols/32;i++){ const uint8_t*p=b+i*34; uint16_t h; memcpy(&h,p,2); double d=h2f(h); for(int j=0;j<32;j++) o[i*32+j]=d*(int8_t)p[2+j]; } return o; }
static void mv(const double*W,long rows,long cols,const double*x,double*y){ for(long r=0;r<rows;r++){ double a=0; for(long k=0;k<cols;k++) a+=W[r*cols+k]*x[k]; y[r]=a; } }
static double sig(double x){ return 1/(1+exp(-x)); }
static double worst[16],refmax[16]; static const char*names[16]; static int nn=0;
static void cmp(const char*nm,const double*a,const float*ref,long n){ int id=-1; for(int i=0;i<nn;i++) if(!strcmp(names[i],nm)) id=i; if(id<0){ id=nn++; names[id]=nm; worst[id]=0; refmax[id]=0; } for(long i=0;i<n;i++){ double d=fabs(a[i]-ref[i]); if(d>worst[id]) worst[id]=d; if(fabs(ref[i])>refmax[id]) refmax[id]=fabs(ref[i]); } }
static void rope(double*x,int pos){ for(int i=0;i<ROT/2;i++){ double th=pos*pow(1e7,-2.0*i/ROT),c=cos(th),s=sin(th),a=x[i],b=x[i+ROT/2]; x[i]=a*c-b*s; x[i+ROT/2]=a*s+b*c; } }
static void rmsn(double*x,const float*w,double eps){ double ss=0; for(int i=0;i<D;i++) ss+=x[i]*x[i]; double r=1/sqrt(ss/D+eps); for(int i=0;i<D;i++) x[i]=x[i]*r*w[i]; }
int main(int argc,char**argv){
  if(argc<5) return 1; const char*wd=argv[1],*dd=argv[2]; int L=atoi(argv[3]),nt=atoi(argv[4]),Q=getenv("QACT")!=0; char nm[256],fn[128]; const double eps=9.999999974752427e-07;
  #define W8(var,suffix,rows,cols) snprintf(nm,sizeof nm,"blk.%d.%s.bin",L,suffix); double*var=deq8(rd(wd,nm,0),rows,cols);
  W8(Wq,"attn_q.weight",8192,E) W8(Wk,"attn_k.weight",512,E) W8(Wv,"attn_v.weight",512,E) W8(Wo,"attn_output.weight",E,4096)
  snprintf(nm,sizeof nm,"blk.%d.attn_q_norm.weight.bin",L); float*qn=rd(wd,nm,0); snprintf(nm,sizeof nm,"blk.%d.attn_k_norm.weight.bin",L); float*kn=rd(wd,nm,0);
  float*hm,*d_q,*d_k,*d_pre,*d_gated,*d_out;
  snprintf(fn,sizeof fn,"hc_mixed-%d.0.f32",L); hm=rd(dd,fn,0); snprintf(fn,sizeof fn,"Qcur-%d.0.f32",L); d_q=rd(dd,fn,0); snprintf(fn,sizeof fn,"Kcur-%d.1.f32",L); d_k=rd(dd,fn,0);
  snprintf(fn,sizeof fn,"attn_pregate-%d.0.f32",L); d_pre=rd(dd,fn,0); snprintf(fn,sizeof fn,"attn_gated-%d.0.f32",L); d_gated=rd(dd,fn,0); snprintf(fn,sizeof fn,"attn_output-%d.0.f32",L); d_out=rd(dd,fn,0);
  static double Kc[2048][NKV*D],Vc[2048][NKV*D]; static double cur[E],qf[8192],kp[512],vp[512],q[NH*D],ao[NH*D],gt[NH*D],y[E],outall[64*E]; double sc[2048];
  for(int t=0;t<nt;t++){
    for(int i=0;i<E;i++) cur[i]=hm[(size_t)t*E+i]; if(Q) qact(cur,E);
    mv(Wq,8192,E,cur,qf); mv(Wk,512,E,cur,kp); mv(Wv,512,E,cur,vp);
    for(int h=0;h<NH;h++){ for(int d=0;d<D;d++){ q[h*D+d]=qf[h*2*D+d]; gt[h*D+d]=qf[h*2*D+D+d]; } rmsn(q+h*D,qn,eps); rope(q+h*D,t); }
    for(int g=0;g<NKV;g++){ for(int d=0;d<D;d++){ Kc[t][g*D+d]=kp[g*D+d]; Vc[t][g*D+d]=vp[g*D+d]; } rmsn(Kc[t]+g*D,kn,eps); rope(Kc[t]+g*D,t); }
    cmp("Qcur(rope)",q,d_q+(size_t)t*NH*D,NH*D); cmp("Kcur(rope)",Kc[t],d_k+(size_t)t*NKV*D,NKV*D);
    for(int h=0;h<NH;h++){ int g=h/(NH/NKV); double m=-1e300; for(int p=0;p<=t;p++){ double s=0; for(int d=0;d<D;d++) s+=q[h*D+d]*Kc[p][g*D+d]; sc[p]=s/16.0; if(sc[p]>m) m=sc[p]; }
      double sum=0; for(int p=0;p<=t;p++){ sc[p]=exp(sc[p]-m); sum+=sc[p]; } for(int d=0;d<D;d++){ double a=0; for(int p=0;p<=t;p++) a+=sc[p]*Vc[p][g*D+d]; ao[h*D+d]=a/sum; } }
    cmp("attn_pregate",ao,d_pre+(size_t)t*NH*D,NH*D);
    for(int i=0;i<NH*D;i++) ao[i]*=sig(gt[i]); cmp("attn_gated",ao,d_gated+(size_t)t*NH*D,NH*D);
    if(Q) qact(ao,NH*D); mv(Wo,E,4096,ao,y); cmp("attn_output",y,d_out+(size_t)t*E,E); memcpy(outall+(size_t)t*E,y,8*E);
  }
  if(getenv("QSA_OUT")){ FILE*f=fopen(getenv("QSA_OUT"),"wb"); fwrite(outall,8,(size_t)nt*E,f); fclose(f); }
  for(int i=0;i<nn;i++) printf("%-12s max|d|=%.3e  max|ref|=%.3e  rel=%.2e\n",names[i],worst[i],refmax[i],worst[i]/refmax[i]);
  return 0; }
