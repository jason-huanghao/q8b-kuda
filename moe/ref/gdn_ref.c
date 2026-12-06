// fp64 CPU reference of one qwen4exp GatedDeltaNet layer, run token by token (decode semantics: conv state + 32 x 128x128 delta-rule state),
// checked per token against llama.cpp dumps.  usage: gdn_ref WDIR DUMPDIR LAYER NTOK     env QACT=1: emulate llama.cpp's Q8_0 activation quantization
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdint.h>
#define E 2048
#define NV 32
#define NK 16
#define S 128
#define CH 8192
static float h2f(uint16_t h){ uint32_t s=(h>>15)&1,e=(h>>10)&31,m=h&1023; float v; if(!e) v=ldexpf((float)m,-24); else if(e==31) v=m?NAN:INFINITY; else v=ldexpf((float)(m+1024),(int)e-25); return s?-v:v; }
static float f2h2f(float v){ union{float f;uint32_t u;}c={v}; uint32_t s=c.u>>31; int e=(int)((c.u>>23)&255)-127; if(e>15) return s?-INFINITY:INFINITY; if(e<-24) return 0; double a=fabs((double)v),q=e<-14?ldexp(1,-24):ldexp(1,e-10); a=nearbyint(a/q)*q; return s?-a:a; }
static void qact(double*v,int n){ for(int b=0;b<n;b+=32){ double am=0; for(int j=0;j<32;j++) if(fabs(v[b+j])>am) am=fabs(v[b+j]); float d=am/127.0f, dh=f2h2f(d), id=d?1.0f/d:0; for(int j=0;j<32;j++) v[b+j]=nearbyintf((float)v[b+j]*id)*dh; } }
static void*rd(const char*dir,const char*name,size_t*n){ char p[512]; snprintf(p,sizeof p,"%s/%s",dir,name); FILE*f=fopen(p,"rb"); if(!f){fprintf(stderr,"cannot open %s\n",p);exit(2);} fseek(f,0,SEEK_END); long sz=ftell(f); fseek(f,0,SEEK_SET); void*b=malloc(sz); if(fread(b,1,sz,f)!=(size_t)sz) exit(3); fclose(f); if(n)*n=sz; return b; }
static double*deq8(const uint8_t*b,long rows,long cols){ double*o=malloc(sizeof(double)*rows*cols); for(long i=0;i<rows*cols/32;i++){ const uint8_t*p=b+i*34; uint16_t h; memcpy(&h,p,2); double d=h2f(h); for(int j=0;j<32;j++) o[i*32+j]=d*(int8_t)p[2+j]; } return o; }
static void mv(const double*W,long rows,long cols,const double*x,double*y){ for(long r=0;r<rows;r++){ double a=0; for(long k=0;k<cols;k++) a+=W[r*cols+k]*x[k]; y[r]=a; } }
static double sig(double x){ return 1/(1+exp(-x)); }
static double *OUTLO,*OUTAO;
static double worst[32]; static double refmax[32]; static const char*names[32]; static int nn=0;
static void cmp(const char*nm,const double*a,const float*ref,long n){ int id=-1; for(int i=0;i<nn;i++) if(!strcmp(names[i],nm)) id=i; if(id<0){ id=nn++; names[id]=nm; worst[id]=0; refmax[id]=0; } for(long i=0;i<n;i++){ double d=fabs(a[i]-ref[i]); if(d>worst[id]) worst[id]=d; if(fabs(ref[i])>refmax[id]) refmax[id]=fabs(ref[i]); } }
int main(int argc,char**argv){
  if(argc<5) return 1; const char*wd=argv[1],*dd=argv[2]; int L=atoi(argv[3]),nt=atoi(argv[4]); int Q=getenv("QACT")!=0; char nm[256];
  #define W8(var,suffix,rows,cols) snprintf(nm,sizeof nm,"blk.%d.%s.bin",L,suffix); double*var=deq8(rd(wd,nm,0),rows,cols);
  W8(Wqkvz,"attn_qkv_gate.weight",12288,E) W8(Wba,"ssm_beta_alpha.weight",64,E) W8(Wout,"ssm_out.weight",E,4096)
  snprintf(nm,sizeof nm,"blk.%d.ssm_conv1d.weight.bin",L); float*cw=rd(wd,nm,0);
  snprintf(nm,sizeof nm,"blk.%d.ssm_dt.bias.bin",L); float*dt=rd(wd,nm,0);
  snprintf(nm,sizeof nm,"blk.%d.ssm_a.bin",L); float*A=rd(wd,nm,0);
  snprintf(nm,sizeof nm,"blk.%d.ssm_norm.weight.bin",L); float*nw=rd(wd,nm,0);
  char fn[128]; float*hm,*d_qkvz,*d_ba,*d_bs,*d_sp,*d_g,*d_cr,*d_cs,*d_q,*d_k,*d_v,*d_ao,*d_fo,*d_lo,*d_ns;
  #define DP(var,name) snprintf(fn,sizeof fn,"%s-%d.0.f32",name,L); var=rd(dd,fn,0);
  DP(hm,"hc_mixed") DP(d_qkvz,"linear_attn_qkvz") DP(d_ba,"beta_alpha") DP(d_bs,"beta_sigmoid") DP(d_sp,"a_softplus") DP(d_g,"gate") DP(d_cr,"conv_output_raw") DP(d_cs,"conv_output_silu")
  DP(d_q,"q_conv_predelta") DP(d_k,"k_conv_predelta") DP(d_ao,"attn_output") DP(d_fo,"final_output") DP(d_lo,"linear_attn_out") DP(d_ns,"new_state")
  OUTLO=malloc(8*(size_t)nt*E); OUTAO=malloc(8*(size_t)nt*NV*S);
  const double eps=9.999999974752427e-07; double*st=calloc((size_t)NV*S*S,8), hist[CH][3]; memset(hist,0,sizeof hist);
  static double cur[E],qkvz[12288],ba[64],cr[CH],cs[CH],q[NK*S],k[NK*S],v[NV*S],ao[NV*S],fo[4096],lo[E],beta[NV],gate[NV],sp[NV];
  for(int t=0;t<nt;t++){
    for(int i=0;i<E;i++) cur[i]=hm[(size_t)t*E+i]; if(Q) qact(cur,E);
    mv(Wqkvz,12288,E,cur,qkvz); mv(Wba,64,E,cur,ba);
    cmp("qkvz",qkvz,d_qkvz+(size_t)t*12288,12288); cmp("beta_alpha",ba,d_ba+(size_t)t*64,64);
    for(int h=0;h<NV;h++){ beta[h]=sig(ba[h]); double x=ba[32+h]+dt[h]; sp[h]=x>20?x:log1p(exp(x)); gate[h]=sp[h]*A[h]; }
    cmp("beta_sigmoid",beta,d_bs+(size_t)t*NV,NV); cmp("a_softplus",sp,d_sp+(size_t)t*NV,NV); cmp("gate",gate,d_g+(size_t)t*NV,NV);
    for(int c=0;c<CH;c++){ double w4[4]={hist[c][0],hist[c][1],hist[c][2],qkvz[c]}; double a=0; for(int i=0;i<4;i++) a+=w4[i]*cw[c*4+i]; cr[c]=a; cs[c]=a*sig(a); hist[c][0]=hist[c][1]; hist[c][1]=hist[c][2]; hist[c][2]=qkvz[c]; }
    cmp("conv_raw",cr,d_cr+(size_t)t*CH,CH); cmp("conv_silu",cs,d_cs+(size_t)t*CH,CH);
    for(int h=0;h<NK;h++){ double sq=0,sk=0; for(int i=0;i<S;i++){ sq+=cs[h*S+i]*cs[h*S+i]; sk+=cs[2048+h*S+i]*cs[2048+h*S+i]; } for(int i=0;i<S;i++){ q[h*S+i]=cs[h*S+i]/sqrt(sq+eps); k[h*S+i]=cs[2048+h*S+i]/sqrt(sk+eps); } }
    for(int i=0;i<NV*S;i++) v[i]=cs[4096+i];
    cmp("q_l2",q,d_q+(size_t)t*NK*S,NK*S); cmp("k_l2",k,d_k+(size_t)t*NK*S,NK*S);
    for(int h=0;h<NV;h++){ double*M=st+(size_t)h*S*S; const double*kk=k+(h%NK)*S,*qq=q+(h%NK)*S; double dec=exp(gate[h]);
      for(int j=0;j<S;j++){ double*r=M+j*S,dot=0; for(int i=0;i<S;i++){ r[i]*=dec; dot+=r[i]*kk[i]; } double dl=(v[h*S+j]-dot)*beta[h]; double o=0; for(int i=0;i<S;i++){ r[i]+=dl*kk[i]; o+=r[i]*qq[i]; } ao[h*S+j]=o/sqrt((double)S); } }
    cmp("attn_output",ao,d_ao+(size_t)t*NV*S,NV*S);
    for(int h=0;h<NV;h++){ double ss=0; for(int j=0;j<S;j++) ss+=ao[h*S+j]*ao[h*S+j]; double r=1/sqrt(ss/S+eps); for(int j=0;j<S;j++) fo[h*S+j]=ao[h*S+j]*r*nw[j]*sig(qkvz[8192+h*S+j]); }
    cmp("final_output",fo,d_fo+(size_t)t*4096,4096);
    if(Q) qact(fo,4096);
    mv(Wout,E,4096,fo,lo); cmp("linear_attn_out",lo,d_lo+(size_t)t*E,E);
    memcpy(OUTLO+(size_t)t*E,lo,8*E); memcpy(OUTAO+(size_t)t*NV*S,ao,8*NV*S);
  }
  if(nt==12) cmp("new_state",st,d_ns,(long)NV*S*S);   /* NOTE: llama.cpp stores state transposed (s[j*S+i] = M[j][i]) = the same layout as mine */
  if(getenv("GDN_OUT")){ FILE*f=fopen(getenv("GDN_OUT"),"wb"); fwrite(OUTLO,8,(size_t)nt*E,f); fwrite(OUTAO,8,(size_t)nt*NV*S,f); fwrite(st,8,(size_t)NV*S*S,f); fclose(f); }
  for(int i=0;i<nn;i++) printf("%-16s max|d|=%.3e  max|ref|=%.3e  rel=%.2e\n",names[i],worst[i],refmax[i],worst[i]/refmax[i]);
  return 0; }
