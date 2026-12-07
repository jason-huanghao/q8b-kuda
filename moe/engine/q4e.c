/* q4e: qwen4exp (35B-A3B hybrid GDN + QSA + hyper-connections + MoE) decode engine on KUDA/Vulkan (Turnip), batch-1, one token at a time.
 *   q4e MODEL.gguf IMAGE.q8b --ids 1,2,3 [--gen N] [--layers NL] [--check DUMPDIR] [--stream-from L] [--cap-gb G]
 * Prompt tokens are run through the same decode path one by one.  Every kernel was validated individually against fp64 references (RESULTS.md steps 7-10).
 * Limits of this first version: contexts <= 2048 (QSA = dense GQA), MTP block (layer 40) unused, PLE on the host except its two GEMVs, tokenization outside. */
#define _GNU_SOURCE
#include <kuda.h>
#include <math.h>
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <stdarg.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <pthread.h>
#include "q8_0_repack.h"
#include "q6k_repack.h"
#define CHECK(c) do{ CUresult r_=(c); if(r_){ const char*s_=0; kuGetErrorString(r_,&s_); fprintf(stderr,"%s:%d %s (%d)\n",__FILE__,__LINE__,s_?s_:"err",r_); exit(1); } }while(0)
#define E 2048
#define HC 4
#define NLAY 40
#define MAXCTX 2048
#define NEXP 256
#define NUSED 8
#define FFE 512
static double now(void){ struct timespec t; clock_gettime(CLOCK_MONOTONIC,&t); return t.tv_sec+t.tv_nsec*1e-9; }
/* ---------------- GGUF ---------------- */
typedef struct { char name[96]; int nd; uint64_t dim[4]; int type; uint64_t off; } TI;
static TI *TS; static int NT; static uint8_t *MAP; static uint64_t DATA0; static size_t FSIZE; static int GFD;
typedef struct { uint64_t *v; int n; } U64A;
static U64A KV_MULT, KV_VOC, KV_OFF;
static const uint8_t *gp; static uint64_t rdu(int n){ uint64_t v=0; memcpy(&v,gp,n); gp+=n; return v; }
static void rdstr(char*o,int cap){ uint64_t n=rdu(8); int c=n<(uint64_t)cap-1?(int)n:cap-1; memcpy(o,gp,c); o[c]=0; gp+=n; }
static int tsz(int t){ static const int s[13]={1,1,2,2,4,4,4,1,0,0,8,8,8}; return s[t]; }
static void skipval(int t){ if(t==8){ uint64_t n=rdu(8); gp+=n; } else if(t==9){ int et=(int)rdu(4); uint64_t n=rdu(8); for(uint64_t i=0;i<n;i++) skipval(et); } else gp+=tsz(t); }
static void gguf_open(const char*path){
  int fd=open(path,O_RDONLY); if(fd<0){ perror(path); exit(2);} GFD=fd; struct stat st; fstat(fd,&st); FSIZE=st.st_size; MAP=mmap(0,FSIZE,PROT_READ,MAP_SHARED,fd,0); if(MAP==MAP_FAILED){ perror("mmap"); exit(2);}
  gp=MAP; if(memcmp(gp,"GGUF",4)){ fprintf(stderr,"not gguf\n"); exit(2);} gp+=4; rdu(4); uint64_t nt=rdu(8), nkv=rdu(8); char key[128];
  for(uint64_t i=0;i<nkv;i++){ rdstr(key,128); int t=(int)rdu(4);
    U64A*dst=!strcmp(key,"qwen4exp.ple.layer_multipliers")?&KV_MULT:!strcmp(key,"qwen4exp.ple.head_vocab_sizes")?&KV_VOC:!strcmp(key,"qwen4exp.ple.head_offsets")?&KV_OFF:0;
    if(dst&&t==9){ int et=(int)rdu(4); uint64_t n=rdu(8); dst->v=malloc(8*n); dst->n=(int)n; for(uint64_t j=0;j<n;j++) dst->v[j]=rdu(tsz(et)); } else skipval(t); }
  TS=calloc(nt,sizeof(TI)); NT=(int)nt;
  for(uint64_t i=0;i<nt;i++){ TI*t=&TS[i]; rdstr(t->name,96); t->nd=(int)rdu(4); for(int d=0;d<t->nd;d++) t->dim[d]=rdu(8); t->type=(int)rdu(4); t->off=rdu(8); }
  DATA0=((uint64_t)(gp-MAP)+31)/32*32; }
static TI*tget(const char*name){ for(int i=0;i<NT;i++) if(!strcmp(TS[i].name,name)) return &TS[i]; fprintf(stderr,"tensor %s not found\n",name); exit(2); }
static TI*tgetf(int L,const char*suffix){ char n[128]; snprintf(n,sizeof n,"blk.%d.%s",L,suffix); return tget(n); }
static int thas(int L,const char*suffix){ char n[128]; snprintf(n,sizeof n,"blk.%d.%s",L,suffix); for(int i=0;i<NT;i++) if(!strcmp(TS[i].name,n)) return 1; return 0; }
static const uint8_t*tdata(const TI*t){ return MAP+DATA0+t->off; }
static size_t tbytes(const TI*t){ uint64_t n=1; for(int d=0;d<t->nd;d++) n*=t->dim[d]; switch(t->type){ case 0: return n*4; case 1: case 30: return n*2; case 6: return n/32*22; case 8: return n/32*34; case 12: return n/256*144; case 13: return n/256*176; case 14: return n/256*210; } fprintf(stderr,"type %d\n",t->type); exit(2); }
/* load-time I/O: a reader thread pulls layer L+1's tensors into the page cache (readahead) while layer L is copied/repacked;
 * after a layer is on the device its file pages are dropped so the page cache does not push GPU buffers / other processes to swap.
 * The big randomly-read tables (PLE n-gram table, token embedding) get MADV_RANDOM so runtime lookups fault single pages. */
static int blk_of(const char*n){ return strncmp(n,"blk.",4)?-1:atoi(n+4); }
static void range_of(const TI*t,uint64_t*a,uint64_t*b){ uint64_t s=DATA0+t->off, e=s+tbytes(t); *a=s&~4095ull; *b=e; }
static void layer_io(int L,int drop){ for(int i=0;i<NT;i++){ if(blk_of(TS[i].name)!=L) continue; uint64_t a,b; range_of(&TS[i],&a,&b);
    if(drop){ madvise(MAP+a,b-a,MADV_DONTNEED); posix_fadvise(GFD,a,b-a,POSIX_FADV_DONTNEED); } else readahead(GFD,a,b-a); } }
static volatile int RA_DONE=-1, LOAD_AT=-1; static int RA_NL;
static void*ra_thread(void*u){ (void)u; for(int L=0;L<RA_NL;L++){ while(LOAD_AT<L-1) usleep(2000); layer_io(L,0); RA_DONE=L; } return 0; }
/* RAM guard (this board: 30.7 GiB shared by CPU and GPU, desktop session running).  GPU buffers are driver PFN mappings, so they do not
 * show in our RSS and the kernel OOM killer would otherwise kill the desktop instead of us.  Three guards:
 *   oom_score_adj=1000 (we are always the first victim), a start-up check that MemAvailable covers the weights plus a margin,
 *   and a watchdog thread that exits the process (freeing all GPU memory) if MemAvailable falls under MEMFLOOR. */
static long mem_avail_kb(void){ FILE*f=fopen("/proc/meminfo","r"); if(!f) return -1; char l[128]; long v=-1; while(fgets(l,sizeof l,f)) if(!strncmp(l,"MemAvailable:",13)){ v=atol(l+13); break; } fclose(f); return v; }
static long MEMFLOOR_KB=1536L*1024; static volatile long MEM_MIN_KB=1L<<40;
static void*mem_watchdog(void*u){ (void)u; for(;;){ long a=mem_avail_kb(); if(a>=0&&a<MEM_MIN_KB) MEM_MIN_KB=a;
    if(a>=0&&a<MEMFLOOR_KB){ fprintf(stderr,"\nMEM GUARD: MemAvailable %.2f GiB < floor %.2f GiB, exiting to protect the system\n",a/1048576.0,MEMFLOOR_KB/1048576.0); fflush(stdout); _exit(3); }
    usleep(100000); } return 0; }
static void mem_guard_start(double need_gib,double margin_gib){
  FILE*f=fopen("/proc/self/oom_score_adj","w"); if(f){ fputs("1000",f); fclose(f); }
  long a=mem_avail_kb(); for(int w=0;w<120&&a>=0&&a/1048576.0<need_gib+margin_gib;w++){ if(!w) printf("mem guard: waiting for RAM (a previous GPU process may still be freeing)\n"); usleep(500000); a=mem_avail_kb(); }
  printf("mem guard: MemAvailable %.2f GiB, need %.2f + margin %.2f GiB, floor %.2f GiB\n",a/1048576.0,need_gib,margin_gib,MEMFLOOR_KB/1048576.0);
  if(a>=0&&a/1048576.0<need_gib+margin_gib){ fprintf(stderr,"MEM GUARD: not enough free RAM to start (close apps or lower --cap-gb)\n"); exit(4); }
  pthread_t t; pthread_create(&t,0,mem_watchdog,0); pthread_detach(t); }
/* ---------------- device memory ---------------- */
static size_t DEVBYTES; static size_t CAPBYTES=(size_t)22.0*1024*1024*1024;
static CUdeviceptr dalloc(size_t n){ CUdeviceptr p; CHECK(kuMemAlloc(&p,(n+255)&~255ul)); DEVBYTES+=n; return p; }
static CUdeviceptr up_f32(const TI*t){ size_t n=tbytes(t); CUdeviceptr p=dalloc(n); CHECK(kuMemcpyHtoD(p,tdata(t),n)); return p; }
static CUdeviceptr up_f32_cat(const TI*a,const TI*b){ size_t na=tbytes(a),nb=tbytes(b); CUdeviceptr p=dalloc(na+nb); CHECK(kuMemcpyHtoD(p,tdata(a),na)); CHECK(kuMemcpyHtoD(p+na,tdata(b),nb)); return p; }
static CUdeviceptr up_q8(const TI**ts,int n){ size_t tot=0; for(int i=0;i<n;i++) tot+=tbytes(ts[i]); CUdeviceptr p=dalloc(tot); size_t at=0; const size_t CH=272*65536; uint8_t*tmp=malloc(CH);
  for(int i=0;i<n;i++){ size_t nb=tbytes(ts[i]); if(ts[i]->type!=8||nb%272){ fprintf(stderr,"bad q8 tensor %s\n",ts[i]->name); exit(2);} for(size_t o=0;o<nb;o+=CH){ size_t c=nb-o<CH?nb-o:CH; q8_0_repack_units(tmp,tdata(ts[i])+o,c/272); CHECK(kuMemcpyHtoD(p+at+o,tmp,c)); } at+=nb; } free(tmp); return p; }
static CUdeviceptr up_q8_1(const TI*t){ const TI*a[1]={t}; return up_q8(a,1); }
/* ---------------- model structures ---------------- */
typedef struct { CUdeviceptr norm,wdi,wup; } HCW;
typedef struct {
  int gdn, streamed; HCW hca,hcf;
  /* GDN */ CUdeviceptr w_qkvzba,w_out,gparams,gnorm,conv_state,state;
  /* QSA */ CUdeviceptr w_qkv,w_o,qparams,kv;
  /* FFN */ CUdeviceptr router,w_gu_sh,w_dn_sh;
  CUdeviceptr gu,dn;                       /* resident experts: gate|up contiguous, down (Q6_K repacked) */
  const TI *tg,*tu,*td; int tgu,tdn; size_t eb1,eb2;
} Layer;
static Layer LY[NLAY];
static CUdeviceptr stg_gu,stg_dn;           /* streaming staging for 8 experts */
static CUdeviceptr w_head_norm,w_head_dn,w_head_up,w_lm; static TI*TEMB;
static CUdeviceptr dX,dXN,dLI,dMIX,dY,dBO,dQ,dATT,dGATE,dFIN,dLG,dID,dW,dGU8,dSGU,dHH,dY9,dFFN,dPAD,dLOG,dEMB,dKEY,dVAL;
/* batched (prefill) buffers: BMAX tokens, the per-token globals above are views of token b (bind) */
#define BMAX 64
static CUdeviceptr bX,bXN,bLI,bMIX,bY,bBO,bQ,bATT,bGATE,bFIN,bLG,bID,bW,bGU8,bSGU,bHH,bY9,bFFN,dXQ;
static CUfunction F_bucket,F_mgu4,F_mgu5,F_mdn5,F_mdn6; static CUdeviceptr bLST,dXQ2; static int NOGROUP;
static CUfunction F_quant,F_gemm,F_mixout,F_router_b,F_gdn_pre_b,F_gdn_delta_b; static CUdeviceptr bGT;
static CUmodule MOD; static CUfunction F_norm,F_gemv_tk,F_gate_mix,F_combine,F_q8,F_gdn_pre,F_gdn_delta,F_gdn_post,F_qsa_prep,F_attn,F_qsa_gate,F_router,F_topk,F_act,F_comb,F_k4,F_k5,F_k6;
static int GRID_UNUSED; static CUdeviceptr NUL;
#define LAUNCH(f,gx,bx,...) do{ void*a_[]={__VA_ARGS__}; CHECK(kuLaunchKernel(f,gx,1,1,bx,1,1,0,NULL,a_,NULL)); }while(0)
static CUfunction F_q8s2,F_d4,F_d5,F_argmax; static CUdeviceptr dPART,dARG;
#define AM_PER 512   /* argmax.comp: logits per workgroup of the partial pass */
/* expert GEMV launch shapes, must match scripts/build-vk-ops-turnip.sh: gate+up (q?k_moe_gemv) bp4 R8 TH64, down (q?k_moe_dn) bp2 R8 TH128, Q6_K down R8 TH128 */
#define GDN_DELTA_WG 128   /* gdn_delta.comp GD_R 4: each 8-lane group 4 state rows -> 512/4 workgroups */
#define MOE_GU_RPW 16
#define MOE_GU_TH 64
static int MOE_DN_RPW=64, MOE_DN_TH=128;   /* env Q4E_DN_RPW / Q4E_DN_TH override, for sweeping a rebuilt down kernel */
static void gemv_q8(CUdeviceptr w,CUdeviceptr x,CUdeviceptr y,int rows,int K){ CUfunction f=K<=1024?F_q8s2:F_q8; LAUNCH(f,(rows+31)/32,128,&w,&x,&y,&rows,&K); }
static void gemv_tk(CUdeviceptr w,CUdeviceptr x,CUdeviceptr y,int rows,int K){ LAUNCH(F_gemv_tk,(rows+3)/4,64,&w,&x,&y,&rows,&K); }
static float EPS=9.999999974752427e-07f;
static void hc_mix(const HCW*h,int head){  /* x -> mixed in dMIX; li in dLI */
  int e=E,hc=HC,z=0,rows=head?256:260,K=HC*E; float sc=1.0f/HC; CUdeviceptr x=dX,xn=dXN,li=dLI,mix=dMIX,pad=dPAD;
  LAUNCH(F_norm,HC,64,&x,&h->norm,&xn,&pad,&e,&hc,&z,&z,&z,&EPS);
  gemv_tk(h->wdi,xn,li,rows,K);
  LAUNCH(F_gate_mix,E/8,64,   /* hc_gate_mix.comp HGM_R 2: 8 outputs per workgroup */ &h->wup,&li,&xn,&mix,&e,&z,&z,&z,&z,&sc); }
static void hc_combine(CUdeviceptr blk){ int e=E,off=256,hc=HC,z=0; float sc=1.0f/HC; CUdeviceptr x=dX,li=dLI,pad=dPAD; (void)pad; LAUNCH(F_combine,(HC*E/4+63)/64,64,&x,&blk,&li,&x,&e,&off,&hc,&z,&z,&sc); }
/* ---------------- layer loading ---------------- */
static float *RT; /* rope table */
static void load_hc(HCW*h,int L,const char*pre){ char n[64]; snprintf(n,sizeof n,"hc_%s_norm.weight",pre); h->norm=up_f32(tgetf(L,n)); snprintf(n,sizeof n,"hc_%s_down_inject.weight",pre); h->wdi=up_q8_1(tgetf(L,n)); snprintf(n,sizeof n,"hc_%s_up.weight",pre); h->wup=up_q8_1(tgetf(L,n)); }
static void load_layer(int L,int stream){
  Layer*y=&LY[L]; y->gdn=thas(L,"ssm_a"); y->streamed=stream; load_hc(&y->hca,L,"attn"); load_hc(&y->hcf,L,"ffn");
  if(y->gdn){ const TI*a[2]={tgetf(L,"attn_qkv_gate.weight"),tgetf(L,"ssm_beta_alpha.weight")}; y->w_qkvzba=up_q8(a,2); y->w_out=up_q8_1(tgetf(L,"ssm_out.weight"));
    const TI*c=tgetf(L,"ssm_conv1d.weight"),*dt=tgetf(L,"ssm_dt.bias"),*sa=tgetf(L,"ssm_a"); size_t nc=tbytes(c); y->gparams=dalloc(nc+tbytes(dt)+tbytes(sa)); CHECK(kuMemcpyHtoD(y->gparams,tdata(c),nc)); CHECK(kuMemcpyHtoD(y->gparams+nc,tdata(dt),tbytes(dt))); CHECK(kuMemcpyHtoD(y->gparams+nc+tbytes(dt),tdata(sa),tbytes(sa)));
    y->gnorm=up_f32(tgetf(L,"ssm_norm.weight")); y->conv_state=dalloc(8192*3*4); CHECK(kuMemsetD8(y->conv_state,0,8192*3*4)); y->state=dalloc((size_t)32*128*128*4); CHECK(kuMemsetD8(y->state,0,(size_t)32*128*128*4)); }
  else { const TI*a[3]={tgetf(L,"attn_q.weight"),tgetf(L,"attn_k.weight"),tgetf(L,"attn_v.weight")}; y->w_qkv=up_q8(a,3); y->w_o=up_q8_1(tgetf(L,"attn_output.weight"));
    size_t np=(512+(size_t)MAXCTX*64)*4; y->qparams=dalloc(np); const TI*qn=tgetf(L,"attn_q_norm.weight"),*kn=tgetf(L,"attn_k_norm.weight"); CHECK(kuMemcpyHtoD(y->qparams,tdata(qn),1024)); CHECK(kuMemcpyHtoD(y->qparams+1024,tdata(kn),1024)); CHECK(kuMemcpyHtoD(y->qparams+2048,RT,(size_t)MAXCTX*64*4));
    y->kv=dalloc((size_t)2*MAXCTX*512*4); }
  y->router=up_f32_cat(tgetf(L,"ffn_gate_inp.weight"),tgetf(L,"ffn_gate_inp_shexp.weight"));
  { const TI*a[2]={tgetf(L,"ffn_gate_shexp.weight"),tgetf(L,"ffn_up_shexp.weight")}; y->w_gu_sh=up_q8(a,2); y->w_dn_sh=up_q8_1(tgetf(L,"ffn_down_shexp.weight")); }
  y->tg=tgetf(L,"ffn_gate_exps.weight"); y->tu=tgetf(L,"ffn_up_exps.weight"); y->td=tgetf(L,"ffn_down_exps.weight"); y->tgu=y->tg->type; y->tdn=y->td->type; if((y->tgu!=12&&y->tgu!=13)||y->tdn<12||y->tdn>14){ fprintf(stderr,"layer %d: expert types gate/up %d down %d have no kernel\n",L,y->tgu,y->tdn); exit(1); }
  y->eb1=tbytes(y->tg)/NEXP; y->eb2=tbytes(y->td)/NEXP;
  if(!stream){ size_t ng=tbytes(y->tg),nu=tbytes(y->tu),nd=tbytes(y->td); y->gu=dalloc(ng+nu); CHECK(kuMemcpyHtoD(y->gu,tdata(y->tg),ng)); CHECK(kuMemcpyHtoD(y->gu+ng,tdata(y->tu),nu));
    y->dn=dalloc(nd); if(y->tdn==14){ const size_t CH=1680*4096; uint8_t*tmp=malloc(CH); for(size_t o=0;o<nd;o+=CH){ size_t c=nd-o<CH?nd-o:CH; q6k_repack_units(tmp,tdata(y->td)+o,c/1680); CHECK(kuMemcpyHtoD(y->dn+o,tmp,c)); } free(tmp); } else CHECK(kuMemcpyHtoD(y->dn,tdata(y->td),nd)); } }
/* ---------------- host helpers ---------------- */
static float h2f(uint16_t h){ uint32_t s=(h>>15)&1,e=(h>>10)&31,m=h&1023; float v; if(!e) v=ldexpf((float)m,-24); else if(e==31) v=m?NAN:INFINITY; else v=ldexpf((float)(m+1024),(int)e-25); return s?-v:v; }
static void deq_q8_row(const uint8_t*p,int K,float*y){ for(int b=0;b<K/32;b++){ const uint8_t*q=p+b*34; uint16_t h; memcpy(&h,q,2); float d=h2f(h); for(int j=0;j<32;j++) y[b*32+j]=d*(int8_t)q[2+j]; } }
static void deq_q50_row(const uint8_t*p,int K,float*y){ for(int b=0;b<K/32;b++){ const uint8_t*q=p+b*22; uint16_t h; uint32_t qh; memcpy(&h,q,2); memcpy(&qh,q+2,4); float d=h2f(h); const uint8_t*qs=q+6;
  for(int j=0;j<16;j++){ int x0=((qs[j]&15)|(((qh>>j)<<4)&16))-16, x1=((qs[j]>>4)|((qh>>(j+12))&16))-16; y[b*32+j]=x0*d; y[b*32+j+16]=x1*d; } } }
/* ---------------- PLE (layer 1) ---------------- */
static float *PLE_HIST;   /* [10][8192] normalized stream history ring */
static int PLE_N; static CUdeviceptr PLE_WK,PLE_WV; static float *PLE_NK,*PLE_NQ,*PLE_NC,*PLE_CW; static TI*PLE_TBL; static int PLE_LAYER=1;
static void gnorm_rows(const float*x,const float*g,float*o){ for(int s=0;s<HC;s++){ double ss=0; for(int i=0;i<E;i++) ss+=(double)x[s*E+i]*x[s*E+i]; float r=1.0f/sqrtf((float)(ss/E)+EPS); for(int i=0;i<E;i++) o[s*E+i]=x[s*E+i]*r*g[s*E+i]; } }
static void ple_apply(const int*toks,int t,float*hid /*[4][2048] in/out*/,const float*dbg_chk){
  const int eos=248044; uint64_t ctx[3]; int cut=0; ctx[0]=toks[t]; for(int s=1;s<3;s++){ int tk=t-s>=0?toks[t-s]:-1; cut=cut||tk<0||tk==eos; ctx[s]=cut?eos:tk; }
  float *emb=malloc(2048*4); int row=0; static float rowbuf[128];
  for(int n=2;n<=3;n++){ uint64_t mixed=ctx[0]*KV_MULT.v[0]; for(int j=1;j<n;j++) mixed^=ctx[j]*KV_MULT.v[j]; int base=(n-2)*8; for(int g=0;g<8;g++){ int h=base+g; uint64_t r=mixed%KV_VOC.v[h]+KV_OFF.v[h]; deq_q50_row(tdata(PLE_TBL)+r*88,128,rowbuf); memcpy(emb+row*128,rowbuf,512); row++; } }
  CHECK(kuMemcpyHtoD(dEMB,emb,2048*4)); gemv_q8(PLE_WK,dEMB,dKEY,8192,2048); gemv_q8(PLE_WV,dEMB,dVAL,2048,2048); CHECK(kuCtxSynchronize());
  float *key=malloc(8192*4),*val=malloc(2048*4),*kn=malloc(8192*4),*qn=malloc(8192*4); CHECK(kuMemcpyDtoH(key,dKEY,8192*4)); CHECK(kuMemcpyDtoH(val,dVAL,2048*4));
  gnorm_rows(key,PLE_NK,kn); gnorm_rows(hid,PLE_NQ,qn); float gate[HC]; for(int s=0;s<HC;s++){ double a=0; for(int i=0;i<E;i++) a+=(double)kn[s*E+i]*qn[s*E+i]; float sv=(float)(a/sqrt(2048.0)); float mag=sqrtf(fmaxf(fabsf(sv),1e-6f)); float sg=sv>0?1.f:sv<0?-1.f:0.f; gate[s]=1.0f/(1.0f+expf(-sg*mag)); }
  float *gated=malloc(8192*4); for(int s=0;s<HC;s++) for(int i=0;i<E;i++) gated[s*E+i]=val[i]*gate[s];
  float *cur=PLE_HIST+(size_t)(t%10)*8192; gnorm_rows(gated,PLE_NC,cur);
  float *conv=malloc(8192*4); for(int c=0;c<8192;c++){ double a=0; for(int k=0;k<4;k++){ int tt=t-(3-k)*3; if(tt>=0) a+=(double)PLE_CW[c*4+k]*PLE_HIST[(size_t)(tt%10)*8192+c]; } float v=(float)a; conv[c]=v/(1.0f+expf(-v)); }
  if(dbg_chk){ double md=0,mr=0; for(int i=0;i<8192;i++){ double d=fabs(conv[i]-dbg_chk[(size_t)t*8192+i]); if(d>md)md=d; if(fabs(dbg_chk[(size_t)t*8192+i])>mr)mr=fabs(dbg_chk[(size_t)t*8192+i]); } printf("  ple_conv_out token %d: max|d| %.3e (max %.3e)\n",t,md,mr); }
  for(int i=0;i<8192;i++) hid[i]+=gated[i]+conv[i];
  free(emb);free(key);free(val);free(kn);free(qn);free(gated);free(conv); }
/* ---------------- one token ---------------- */
static int NLAYERS=NLAY, STREAM_FROM=NLAY, NPROMPT; static const char*CHECKDIR; static float **REFL;   /* reference residuals per layer [12][8192] */
static int HOSTIDS[NUSED]; static double T_STREAM;
static void ffn_block(Layer*y,int L){
  int N=257,K=E,ne=256,nuse=NUSED,nrm=1,z=0,rpe1=FFE,K1=E,rpe2=E,K2=FFE,xs0=0,xs1=FFE,ns=NUSED,sgrows=2*FFE,sdrows=E,sdK=FFE,sgK=E,shoff=256; float sc1=1.0f; CUdeviceptr x=dMIX;
  CUdeviceptr nul=0; LAUNCH(F_router,257,32,&y->router,&x,&nul,&dLG,&N,&K);
  LAUNCH(F_topk,1,64,&dLG,&dID,&dW,&dPAD,&ne,&nuse,&nrm,&z,&z,&sc1);
  CUdeviceptr gu=y->gu,dn=y->dn; size_t eb1=y->eb1,eb2=y->eb2; int es1=(int)(eb1/16),es2=y->tdn==14?(int)(E*(FFE/256)):(int)(eb2/16),mstride=(int)(tbytes(y->tg)/16);
  if(y->streamed){ double t0=now(); CHECK(kuCtxSynchronize()); CHECK(kuMemcpyDtoH(HOSTIDS,dID,NUSED*4)); gu=stg_gu; dn=stg_dn; mstride=(int)(NUSED*eb1/16); static uint8_t tmp[1680*1024];
    for(int s=0;s<NUSED;s++){ int e=HOSTIDS[s]; CHECK(kuMemcpyHtoD(gu+s*eb1,tdata(y->tg)+(size_t)e*eb1,eb1)); CHECK(kuMemcpyHtoD(gu+NUSED*eb1+s*eb1,tdata(y->tu)+(size_t)e*eb1,eb1));
      if(y->tdn==14){ if(eb2>sizeof tmp){ fprintf(stderr,"tmp too small\n"); exit(1);} q6k_repack_units(tmp,tdata(y->td)+(size_t)e*eb2,eb2/1680); CHECK(kuMemcpyHtoD(dn+s*eb2,tmp,eb2)); } else CHECK(kuMemcpyHtoD(dn+s*eb2,tdata(y->td)+(size_t)e*eb2,eb2)); }
    int seq[NUSED]; for(int s=0;s<NUSED;s++) seq[s]=s; CHECK(kuMemcpyHtoD(dID,seq,sizeof seq)); T_STREAM+=now()-t0; }
  CUfunction fg=y->tgu==12?F_k4:F_k5, fd=y->tdn==13?F_d5:y->tdn==14?F_k6:F_d4; unsigned rg=MOE_GU_RPW, rd=MOE_DN_RPW;
  LAUNCH(fg,(NUSED*2*FFE+rg-1)/rg,MOE_GU_TH,&gu,&dID,&x,&dGU8,&rpe1,&K1,&es1,&xs0,&ns,&mstride);
  gemv_q8(y->w_gu_sh,x,dSGU,sgrows,sgK);
  LAUNCH(F_act,72,64,&dGU8,&dW,&dSGU,&dHH,&z,&z,&z,&z,&z,&sc1);
  LAUNCH(fd,(NUSED*E+rd-1)/rd,MOE_DN_TH,&dn,&dID,&dHH,&dY9,&rpe2,&K2,&es2,&xs1,&ns,&z);
  CUdeviceptr hh8=dHH+(size_t)NUSED*FFE*4, y8=dY9+(size_t)NUSED*E*4; gemv_q8(y->w_dn_sh,hh8,y8,sdrows,sdK);
  LAUNCH(F_comb,32,64,&dY9,&dLG,&dFFN,&dPAD,&shoff,&z,&z,&z,&z,&sc1); (void)L; }
static float *HOSTX; static int CUR_T;
static void check_resid(int L){ if(!(CHECKDIR&&REFL[L])) return; CHECK(kuCtxSynchronize()); CHECK(kuMemcpyDtoH(HOSTX,dX,HC*E*4)); double md=0,mr=0; if(L==NLAY-1){ if(CUR_T!=NPROMPT-1) return; } const float*r=REFL[L]+(L==NLAY-1?0:(size_t)CUR_T*8192); for(int i=0;i<8192;i++){ double d=fabs(HOSTX[i]-r[i]); if(d>md)md=d; if(fabs(r[i])>mr)mr=fabs(r[i]); } printf("  tok %2d layer %2d (%s) after attn: residual max|d| %.3e (max %.3e, rel %.2e)\n",CUR_T,L,LY[L].gdn?"GDN":"QSA",md,mr,md/mr); }
static void run_layer(int L,int pos){
  Layer*y=&LY[L]; int z=0,e=E; float sc=1.0f/16.0f;
  hc_mix(&y->hca,0);
  if(y->gdn){ int R1=12288+64,k1=E,k2=4096,ba=12288,zoff=8192; float eps=EPS,l2=1e-6f; CUdeviceptr yy=dY,pad=dPAD,st=y->state,ao=dATT,fin=dFIN,np=y->gnorm,cs=y->conv_state,pr=y->gparams;
    gemv_q8(y->w_qkvzba,dMIX,dY,R1,k1); LAUNCH(F_gdn_pre,65,64,&yy,&pr,&cs,&pad,&ba,&z,&z,&z,&z,&l2); LAUNCH(F_gdn_delta,GDN_DELTA_WG,64,&yy,&st,&ao,&yy,&ba,&z,&z,&z,&z,&eps);
    LAUNCH(F_gdn_post,32,64,&ao,&yy,&np,&fin,&zoff,&z,&z,&z,&z,&eps); gemv_q8(y->w_out,fin,dBO,E,k2); }
  else { int R1=9216,k1=E,k2=4096,voff=MAXCTX*512,H=16,KVH=2,HD=256,maxpos=MAXCTX,plen=pos+1,p=pos; float eps=EPS; CUdeviceptr yy=dY,pr=y->qparams,q=dQ,kv=y->kv,kk=y->kv,vv=y->kv+(size_t)MAXCTX*512*4,at=dATT,ga=dGATE,pad=dPAD;
    gemv_q8(y->w_qkv,dMIX,dY,R1,k1); LAUNCH(F_qsa_prep,20,64,&yy,&pr,&q,&kv,&p,&voff,&z,&z,&z,&eps); LAUNCH(F_attn,16,64,&q,&kk,&vv,&at,&H,&KVH,&HD,&plen,&maxpos,&sc);
    LAUNCH(F_qsa_gate,64,64,&at,&yy,&ga,&pad,&z,&z,&z,&z,&z,&eps); gemv_q8(y->w_o,dGATE,dBO,E,k2); }
  hc_combine(dBO); check_resid(L);
  hc_mix(&y->hcf,0); ffn_block(y,L); hc_combine(dFFN); (void)e; }

static void bind(int b){ dX=bX+(size_t)b*HC*E*4; dXN=bXN+(size_t)b*HC*E*4; dLI=bLI+(size_t)b*512*4; dMIX=bMIX+(size_t)b*E*4; dY=bY+(size_t)b*12400*4; dBO=bBO+(size_t)b*E*4; dQ=bQ+(size_t)b*4096*4; dATT=bATT+(size_t)b*4096*4; dGATE=bGATE+(size_t)b*4096*4; dFIN=bFIN+(size_t)b*4096*4;
  dLG=bLG+(size_t)b*272*4; dID=bID+(size_t)b*64; dW=bW+(size_t)b*64; dGU8=bGU8+(size_t)b*2*NUSED*FFE*4; dSGU=bSGU+(size_t)b*2*FFE*4; dHH=bHH+(size_t)b*9*FFE*4; dY9=bY9+(size_t)b*9*E*4; dFFN=bFFN+(size_t)b*E*4; }
/* int8-dot GEMM over B tokens: quantize the activations (q8_quant), then q8_0p_gemm_i8 in groups of GNT tokens */
#define GNT 16
#define GRPW 16          /* rows per workgroup of the generated kernel: R * TH / 16 (config "4 16 64") */
static void quant_bx(CUdeviceptr x,int ldx,int K,int nvec,int silu_flag,float mul,CUdeviceptr xq){ CUdeviceptr pad=dPAD; int nt=nvec,kk=K,l=ldx,qs=K/256*88; void*a[]={&x,&xq,&pad,&pad,&kk,&nt,&l,&qs,&silu_flag,&mul}; CHECK(kuLaunchKernel(F_quant,(nvec*(K/32)+63)/64,1,1,64,1,1,0,NULL,a,NULL)); }
static void quant_b(CUdeviceptr x,int ldx,int K,int B,int silu_flag,float mul){ quant_bx(x,ldx,K,B,silu_flag,mul,dXQ); }
static void gemm_bx(CUdeviceptr w,CUdeviceptr xq0,int qs,CUdeviceptr y,int ldy,int rows,int K,int B){ float zf=0; CUdeviceptr pad=dPAD;
  for(int g=0;g<B;g+=GNT){ int nb=B-g<GNT?B-g:GNT; CUdeviceptr xq=xq0+(size_t)g*qs*4, yy=y+(size_t)g*ldy*4; int r=rows,k=K,l=ldy; void*a[]={&w,&xq,&yy,&pad,&r,&k,&nb,&qs,&l,&zf}; CHECK(kuLaunchKernel(F_gemm,(rows+GRPW-1)/GRPW,1,1,64,1,1,0,NULL,a,NULL)); } }
static void gemm_b(CUdeviceptr w,CUdeviceptr y,int ldy,int rows,int K,int B){ gemm_bx(w,dXQ,K/256*88,y,ldy,rows,K,B); }
static void hc_mix_b(const HCW*h,int B){
  int e=E,hc=HC,z=0; float sc=1.0f/HC; CUdeviceptr pad=dPAD;
  for(int b=0;b<B;b++){ bind(b); CUdeviceptr x=dX,xn=dXN; LAUNCH(F_norm,HC,64,&x,&h->norm,&xn,&pad,&e,&hc,&z,&z,&z,&EPS); }
  quant_b(bXN,HC*E,HC*E,B,0,0.0f); gemm_b(h->wdi,bLI,512,260,HC*E,B);
  quant_b(bLI,512,256,B,1,sc); gemm_b(h->wup,bGT,8192,HC*E,256,B);
  { CUdeviceptr g=bGT,xn=bXN,mix=bMIX; int sg=8192,sx=8192,sm=E,nb=B; void*a[]={&g,&xn,&mix,&pad,&e,&sg,&sx,&sm,&nb,&sc}; CHECK(kuLaunchKernel(F_mixout,(B*E+63)/64,1,1,64,1,1,0,NULL,a,NULL)); } }
static int CMPL=-1; static void ffn_block_b(Layer*y,int L,int B);
static void ffn_cmp(Layer*y,int L,int B){
  size_t n1=(size_t)BMAX*2*NUSED*FFE,n2=(size_t)BMAX*9*E; float*a1=malloc(n1*4),*a2=malloc(n2*4),*b1=malloc(n1*4),*b2=malloc(n2*4);
  CMPL=-1; NOGROUP=1; ffn_block_b(y,L,B); CHECK(kuCtxSynchronize()); CHECK(kuMemcpyDtoH(a1,bGU8,n1*4)); CHECK(kuMemcpyDtoH(a2,bY9,n2*4));
  NOGROUP=0; ffn_block_b(y,L,B); CHECK(kuCtxSynchronize()); CHECK(kuMemcpyDtoH(b1,bGU8,n1*4)); CHECK(kuMemcpyDtoH(b2,bY9,n2*4));
  double d1=0,m1=0,d2=0,m2=0; for(int t=0;t<B;t++){ for(size_t i=0;i<(size_t)2*NUSED*FFE;i++){ size_t k=(size_t)t*2*NUSED*FFE+i; d1=fmax(d1,fabs(a1[k]-b1[k])); m1=fmax(m1,fabs(a1[k])); } for(size_t i=0;i<(size_t)8*E;i++){ size_t k=(size_t)t*9*E+i; d2=fmax(d2,fabs(a2[k]-b2[k])); m2=fmax(m2,fabs(a2[k])); } }
  printf("  layer %d grouped vs per-slot: gate/up max|d| %.3e (max %.3e), down max|d| %.3e (max %.3e)\n",L,d1,m1,d2,m2); free(a1);free(a2);free(b1);free(b2); }
static void ffn_block_b(Layer*y,int L,int B){
  if(L==CMPL){ ffn_cmp(y,L,B); return; }
  int N=257,K=E,ne=256,nuse=NUSED,nrm=1,z=0,rpe1=FFE,K1=E,rpe2=E,K2=FFE,xs0=0,xs1=FFE,ns=NUSED,shoff=256; float sc1=1.0f; CUdeviceptr nul=0;
  CUdeviceptr gu=y->gu,dn=y->dn; size_t eb1=y->eb1,eb2=y->eb2; int es1=(int)(eb1/16),es2=y->tdn==14?(int)(E*(FFE/256)):(int)(eb2/16),mstride=(int)(tbytes(y->tg)/16);
  CUfunction fg=y->tgu==12?F_k4:F_k5, fd=y->tdn==13?F_d5:y->tdn==14?F_k6:F_d4; unsigned rg=MOE_GU_RPW, rd=MOE_DN_RPW;
  for(int g=0;g<B;g+=16){ int nb=B-g<16?B-g:16,ldx=E,ldo=272; CUdeviceptr x=bMIX+(size_t)g*E*4,o=bLG+(size_t)g*272*4; float zf=0; void*a[]={&y->router,&x,&o,&dPAD,&N,&K,&nb,&ldx,&ldo,&zf}; CHECK(kuLaunchKernel(F_router_b,257,1,1,64,1,1,0,NULL,a,NULL)); }
  for(int b=0;b<B;b++){ bind(b); LAUNCH(F_topk,1,64,&dLG,&dID,&dW,&dPAD,&ne,&nuse,&nrm,&z,&z,&sc1); }
  quant_b(bMIX,E,E,B,0,0.0f); gemm_b(y->w_gu_sh,bSGU,2*FFE,2*FFE,E,B);
  if(!NOGROUP){
    { int nb=B,ldi=16,bm=BMAX; float zf=0; CUdeviceptr ids=bID,lst=bLST,pad=dPAD; void*a[]={&ids,&lst,&pad,&pad,&nb,&ldi,&bm,&z,&z,&zf}; CHECK(kuLaunchKernel(F_bucket,1,1,1,256,1,1,0,NULL,a,NULL)); }
    { CUfunction f=y->tgu==12?F_mgu4:F_mgu5; int p4=FFE,p5=E,p6=es1,p7=E/256*88,p8=BMAX,p9=mstride; CUdeviceptr lst=bLST,xq=dXQ,out=bGU8; void*a[]={&gu,&lst,&xq,&out,&p4,&p5,&p6,&p7,&p8,&p9}; CHECK(kuLaunchKernel(f,2*FFE/16,256,1,64,1,1,0,NULL,a,NULL)); }
    for(int b=0;b<B;b++){ bind(b); LAUNCH(F_act,72,64,&dGU8,&dW,&dSGU,&dHH,&z,&z,&z,&z,&z,&sc1); }
    quant_bx(bHH,FFE,FFE,B*9,0,0.0f,dXQ2);
    { CUfunction f=y->tdn==13?F_mdn5:F_mdn6; int p4=E,p5=FFE,p6=es2,p7=FFE/256*88,p8=BMAX,p9=0; CUdeviceptr lst=bLST,xq=dXQ2,out=bY9; void*a[]={&dn,&lst,&xq,&out,&p4,&p5,&p6,&p7,&p8,&p9}; CHECK(kuLaunchKernel(f,E/16,256,1,64,1,1,0,NULL,a,NULL)); }
    gemm_bx(y->w_dn_sh,dXQ2+(size_t)8*176*4,9*176,bY9+(size_t)NUSED*E*4,9*E,E,FFE,B);
  } else {
  for(int b=0;b<B;b++){ bind(b); CUdeviceptr x=dMIX;
    LAUNCH(fg,(NUSED*2*FFE+rg-1)/rg,MOE_GU_TH,&gu,&dID,&x,&dGU8,&rpe1,&K1,&es1,&xs0,&ns,&mstride);
    LAUNCH(F_act,72,64,&dGU8,&dW,&dSGU,&dHH,&z,&z,&z,&z,&z,&sc1);
    LAUNCH(fd,(NUSED*E+rd-1)/rd,MOE_DN_TH,&dn,&dID,&dHH,&dY9,&rpe2,&K2,&es2,&xs1,&ns,&z); }
  quant_b(bHH+(size_t)NUSED*FFE*4,9*FFE,FFE,B,0,0.0f); gemm_b(y->w_dn_sh,bY9+(size_t)NUSED*E*4,9*E,E,FFE,B); }
  for(int b=0;b<B;b++){ bind(b); LAUNCH(F_comb,32,64,&dY9,&dLG,&dFFN,&dPAD,&shoff,&z,&z,&z,&z,&sc1); } (void)L; }
static void run_layer_b(int L,int pos0,int B,int t0){
  Layer*y=&LY[L]; int z=0; float sc=1.0f/16.0f;
  hc_mix_b(&y->hca,B);
  if(y->gdn){ int ba=12288,zoff=8192; float eps=EPS,l2=1e-6f;
    quant_b(bMIX,E,E,B,0,0.0f); gemm_b(y->w_qkvzba,bY,12400,12352,E,B);
    { CUdeviceptr yy=bY,pr=y->gparams,cs=y->conv_state,pad=dPAD,st=y->state,ao=bATT; int nb=B,ys=12400,os=4096; void*a1[]={&yy,&pr,&cs,&pad,&ba,&nb,&ys,&z,&z,&l2}; CHECK(kuLaunchKernel(F_gdn_pre_b,65,1,1,64,1,1,0,NULL,a1,NULL));
      void*a2[]={&yy,&st,&ao,&yy,&ba,&nb,&ys,&os,&z,&eps}; CHECK(kuLaunchKernel(F_gdn_delta_b,512,1,1,64,1,1,0,NULL,a2,NULL)); }
    for(int b=0;b<B;b++){ bind(b); CUdeviceptr yy=dY,ao=dATT,fin=dFIN,np=y->gnorm; LAUNCH(F_gdn_post,32,64,&ao,&yy,&np,&fin,&zoff,&z,&z,&z,&z,&eps); }
    quant_b(bFIN,4096,4096,B,0,0.0f); gemm_b(y->w_out,bBO,E,E,4096,B); }
  else { int voff=MAXCTX*512,H=16,KVH=2,HD=256,maxpos=MAXCTX; float eps=EPS;
    quant_b(bMIX,E,E,B,0,0.0f); gemm_b(y->w_qkv,bY,12400,9216,E,B);
    for(int b=0;b<B;b++){ bind(b); int p=pos0+b,plen=p+1; CUdeviceptr yy=dY,pr=y->qparams,q=dQ,kv=y->kv,kk=y->kv,vv=y->kv+(size_t)MAXCTX*512*4,at=dATT,ga=dGATE,pad=dPAD;
      LAUNCH(F_qsa_prep,20,64,&yy,&pr,&q,&kv,&p,&voff,&z,&z,&z,&eps); LAUNCH(F_attn,16,64,&q,&kk,&vv,&at,&H,&KVH,&HD,&plen,&maxpos,&sc); LAUNCH(F_qsa_gate,64,64,&at,&yy,&ga,&pad,&z,&z,&z,&z,&z,&eps); }
    quant_b(bGATE,4096,4096,B,0,0.0f); gemm_b(y->w_o,bBO,E,E,4096,B); }
  for(int b=0;b<B;b++){ bind(b); hc_combine(dBO); if(CHECKDIR){ CUR_T=t0+b; check_resid(L); } }
  hc_mix_b(&y->hcf,B); ffn_block_b(y,L,B);
  for(int b=0;b<B;b++){ bind(b); hc_combine(dFFN); } }
static int TOKS[4096];
/* ---------------- quality: KL divergence vs llama.cpp (llama-perplexity --kl-divergence-base file) ----------------
 * Same statistics as llama.cpp's --kl-divergence: per position p >= n_ctx/2 the base log-probs (uint16-compressed) are compared with ours. */
static int KLD_ON, KLD_FIRST, KLD_LAST; static const uint16_t *KLD_BASE; static int KLD_NV;  /* rows for positions FIRST..LAST of the current chunk */
static double K_nll,K_nllb,K_kld,K_pd2,K_maxpd; static long K_n,K_same; static double K_kldmax; static int K_kldmax_pos;
static double K_bk[4]; static long K_bn[4],K_bs[4];   /* quarters of the scored position range */
static void kld_eval(const float*lg,int pos){
  const uint16_t*bp=KLD_BASE+(size_t)(pos-KLD_FIRST)*KLD_NV; int tok=TOKS[pos+1]; const int NVOC=248320;
  float mx=lg[0]; int im=0; for(int i=1;i<NVOC;i++) if(lg[i]>mx){ mx=lg[i]; im=i; }
  double se=0; for(int i=0;i<NVOC;i++) se+=exp((double)lg[i]-mx); double lse=mx+log(se);
  float sc,mn; memcpy(&sc,bp,4); memcpy(&mn,bp+2,4); bp+=4;
  double nll=lse-lg[tok], nllb=-(sc*bp[tok]+mn); double sum=0; int ib=0; float pbm=0;
  for(int i=0;i<NVOC;i++){ float pl=sc*bp[i]+mn; if(i==0||pl>pbm){ pbm=pl; ib=i; } if(pl>-16.f){ double pb=exp(pl); sum+=pb*(pl-(lg[i]-lse)); } }
  K_nll+=nll; K_nllb+=nllb; K_kld+=sum; K_n++; K_same+=(im==ib); { int q=(pos-KLD_FIRST)*4/(KLD_LAST-KLD_FIRST+1); K_bk[q]+=sum; K_bn[q]++; K_bs[q]+=(im==ib); } if(sum>K_kldmax){ K_kldmax=sum; K_kldmax_pos=pos; }
  double pd=exp(-nll)-exp(-nllb); K_pd2+=pd*pd; if(fabs(pd)>K_maxpd) K_maxpd=fabs(pd); }
static int kld_want(int pos){ return KLD_ON&&pos>=KLD_FIRST&&pos<=KLD_LAST; }

static void embed(int tok,float*out){ deq_q8_row(tdata(TEMB)+(size_t)tok*(E/32*34),E,out); }
static double HT[6];   /* host timing per decode step: PLE sync wait, PLE host work + copies, final sync wait, logits readback, argmax, steps */
static int step(int t,int want_logits,int pos,float**logits_out){
  bind(0); CUR_T=t; float x1[E]; embed(TOKS[t],x1); for(int s=0;s<HC;s++) memcpy(HOSTX+s*E,x1,E*4); CHECK(kuMemcpyHtoD(dX,HOSTX,HC*E*4));
  for(int L=0;L<NLAYERS;L++){
    if(L==PLE_LAYER){ double a0=now(); CHECK(kuCtxSynchronize()); double a1=now(); CHECK(kuMemcpyDtoH(HOSTX,dX,HC*E*4)); ple_apply(TOKS,t,HOSTX,0); CHECK(kuMemcpyHtoD(dX,HOSTX,HC*E*4)); HT[0]+=a1-a0; HT[1]+=now()-a1; }
    run_layer(L,pos); }
  if(!want_logits&&!kld_want(t)) return -1;
  HCW hh={w_head_norm,w_head_dn,w_head_up}; hc_mix(&hh,1); gemv_q8(w_lm,dMIX,dLOG,248320,E);
  static int cpu_am=-1, am_check; if(cpu_am<0){ cpu_am=getenv("Q4E_CPU_ARGMAX")!=0; am_check=getenv("Q4E_ARGMAX_CHECK")!=0; }
  if(!logits_out&&!kld_want(t)&&!cpu_am){   /* greedy token on the GPU: read back 4 bytes instead of 1 MB of logits */
    int n=248320,z=0,per=AM_PER,one=1,G=(n+AM_PER-1)/AM_PER; float zf=0; CUdeviceptr nul=dPAD;
    LAUNCH(F_argmax,G,64,&dLOG,&dPART,&dARG,&nul,&n,&z,&per,&z,&z,&zf); LAUNCH(F_argmax,1,64,&dLOG,&dPART,&dARG,&nul,&G,&one,&per,&z,&z,&zf);
    double c0=now(); CHECK(kuCtxSynchronize()); double c1=now(); int best; CHECK(kuMemcpyDtoH(&best,dARG,4)); HT[2]+=c1-c0; HT[3]+=now()-c1; HT[5]+=1;
    if(am_check){ static float*l2; if(!l2) l2=malloc(248320*4); CHECK(kuMemcpyDtoH(l2,dLOG,248320*4)); int b2=0; for(int i=1;i<248320;i++) if(l2[i]>l2[b2]) b2=i;
      if(b2!=best){ fprintf(stderr,"ARGMAX MISMATCH at t=%d: gpu %d cpu %d\n",t,best,b2); exit(6); } }
    return best; }
  double b0=now(); CHECK(kuCtxSynchronize()); double b1=now();
  static float *lg; if(!lg) lg=malloc(248320*4); CHECK(kuMemcpyDtoH(lg,dLOG,248320*4)); double b2=now(); if(kld_want(t)) kld_eval(lg,t); if(logits_out) *logits_out=lg; int best=0; for(int i=1;i<248320;i++) if(lg[i]>lg[best]) best=i;
  HT[2]+=b1-b0; HT[3]+=b2-b1; HT[4]+=now()-b2; HT[5]+=1; return best; }
static int NOBATCH;
static int step_batch(int t0,int B,int want_logits,float**logits_out){
  CUR_T=t0; float x1[E];
  for(int b=0;b<B;b++){ embed(TOKS[t0+b],x1); for(int s=0;s<HC;s++) memcpy(HOSTX+((size_t)b*HC+s)*E,x1,E*4); }
  CHECK(kuMemcpyHtoD(bX,HOSTX,(size_t)B*HC*E*4));
  for(int L=0;L<NLAYERS;L++){
    if(L==PLE_LAYER){ CHECK(kuCtxSynchronize()); CHECK(kuMemcpyDtoH(HOSTX,bX,(size_t)B*HC*E*4)); for(int b=0;b<B;b++) ple_apply(TOKS,t0+b,HOSTX+(size_t)b*HC*E,0); CHECK(kuMemcpyHtoD(bX,HOSTX,(size_t)B*HC*E*4)); }
    run_layer_b(L,t0,B,t0); }
  if(KLD_ON){ static float*kl; if(!kl) kl=malloc(248320*4); HCW hh={w_head_norm,w_head_dn,w_head_up};
    for(int b=0;b<B;b++){ if(!kld_want(t0+b)) continue; bind(b); hc_mix(&hh,1); gemv_q8(w_lm,dMIX,dLOG,248320,E); CHECK(kuCtxSynchronize()); CHECK(kuMemcpyDtoH(kl,dLOG,248320*4)); kld_eval(kl,t0+b); } }
  if(!want_logits) return -1;
  bind(B-1); HCW hh={w_head_norm,w_head_dn,w_head_up}; hc_mix(&hh,1); gemv_q8(w_lm,dMIX,dLOG,248320,E); CHECK(kuCtxSynchronize());
  static float *lg; if(!lg) lg=malloc(248320*4); CHECK(kuMemcpyDtoH(lg,dLOG,248320*4)); if(logits_out) *logits_out=lg; int best=0; for(int i=1;i<248320;i++) if(lg[i]>lg[best]) best=i; return best; }
static void reset_state(void){ for(int L=0;L<NLAYERS;L++) if(LY[L].gdn){ CHECK(kuMemsetD8(LY[L].state,0,(size_t)32*128*128*4)); CHECK(kuMemsetD8(LY[L].conv_state,0,8192*3*4)); } memset(PLE_HIST,0,(size_t)10*8192*4); CHECK(kuCtxSynchronize()); }
static void run_kld(const char*path,int maxchunks){
  FILE*f=fopen(path,"rb"); if(!f){ perror(path); exit(2);} char mg[8]; int nctx,nvoc,nch; if(fread(mg,1,8,f)!=8||memcmp(mg,"_logits_",8)){ fprintf(stderr,"not a kld base file\n"); exit(2);}
  if(fread(&nctx,4,1,f)!=1||fread(&nvoc,4,1,f)!=1||fread(&nch,4,1,f)!=1) exit(2); if(nvoc!=248320||nctx>MAXCTX||nctx>4096){ fprintf(stderr,"kld: n_ctx %d n_vocab %d unsupported\n",nctx,nvoc); exit(2);}
  int*toks=malloc((size_t)nch*nctx*4); if(fread(toks,4,(size_t)nch*nctx,f)!=(size_t)nch*nctx) exit(2);
  KLD_NV=2*((nvoc+1)/2)+4; int first=nctx/2, nrow=nctx-1-first; uint16_t*base=malloc((size_t)nrow*KLD_NV*2); if(maxchunks<=0||maxchunks>nch) maxchunks=nch;
  printf("kld: %s n_ctx %d chunks %d (using %d), scoring positions %d..%d, path %s\n",path,nctx,nch,maxchunks,first,nctx-2,NOBATCH?"decode (per-token GEMV)":"batched prefill (int8 GEMM)");
  KLD_ON=1; KLD_FIRST=first; KLD_LAST=nctx-2; KLD_BASE=base; double t0=now();
  for(int c=0;c<maxchunks;c++){ if(fread(base,2,(size_t)nrow*KLD_NV,f)!=(size_t)nrow*KLD_NV){ fprintf(stderr,"kld: short file\n"); exit(2);} memcpy(TOKS,toks+(size_t)c*nctx,(size_t)nctx*4); reset_state();
    if(NOBATCH){ for(int t=0;t<nctx-1;t++) step(t,0,t,0); } else { for(int t=0;t<nctx-1;){ int B=nctx-1-t<BMAX?nctx-1-t:BMAX; step_batch(t,B,0,0); t+=B; } }
    printf("kld: chunk %d done, running mean KLD %.6f, same top %.2f%%, PPL ours %.4f base %.4f (%.1f s)\n",c,K_kld/K_n,100.0*K_same/K_n,exp(K_nll/K_n),exp(K_nllb/K_n),now()-t0); fflush(stdout); }
  double ppl=exp(K_nll/K_n),pplb=exp(K_nllb/K_n);
  printf("KLD RESULT: positions %ld | mean KLD %.6f | max KLD %.4f (pos %d) | same top-1 %.3f%% | PPL ours %.4f llama.cpp %.4f (ratio %.5f) | RMS dp %.4f%% max |dp| %.4f\n",K_n,K_kld/K_n,K_kldmax,K_kldmax_pos,100.0*K_same/K_n,ppl,pplb,ppl/pplb,100*sqrt(K_pd2/K_n),K_maxpd);
  printf("KLD by position quarter (%d..%d):",first,nctx-2); for(int q=0;q<4;q++) printf("  [%d] mean %.6f top1 %.2f%%",q,K_bk[q]/K_bn[q],100.0*K_bs[q]/K_bn[q]); printf("\n");
  fclose(f); free(base); free(toks); }
/* --bbench: cost of one batched pass of B tokens (with logits at every position, as an MTP verify step needs) against B=1 decode steps.
 * Positions keep advancing from the end of the prompt; only the time matters, the generated state is thrown away. */
static int cmpd(const void*a,const void*b){ double d=*(const double*)a-*(const double*)b; return d<0?-1:d>0; }
static void run_bbench(int pos){
  const int Bs[]={1,2,3,4,8}; static float*lg; if(!lg) lg=malloc(248320*4); HCW hh={w_head_norm,w_head_dn,w_head_up}; double dec[7];
  for(int r=0;r<7;r++){ TOKS[pos]=TOKS[pos%NPROMPT]; float*l; double s=now(); step(pos,1,pos,&l); dec[r]=now()-s; pos++; }
  qsort(dec+2,5,sizeof(double),cmpd); double d1=dec[4]; printf("bbench: decode step (median of 5) %.1f ms\n",d1*1e3);
  for(unsigned i=0;i<sizeof Bs/sizeof Bs[0];i++){ int B=Bs[i]; double tb[4],tl[4];
    for(int r=0;r<4;r++){ for(int b=0;b<B;b++) TOKS[pos+b]=TOKS[(pos+b)%NPROMPT];
      double s=now(); step_batch(pos,B,0,0); CHECK(kuCtxSynchronize()); double m=now(); for(int b=0;b<B;b++){ bind(b); hc_mix(&hh,1); gemv_q8(w_lm,dMIX,dLOG,248320,E); CHECK(kuCtxSynchronize()); CHECK(kuMemcpyDtoH(lg,dLOG,248320*4)); }
      tb[r]=m-s; tl[r]=now()-m; pos+=B; }
    qsort(tb+1,3,sizeof(double),cmpd); qsort(tl+1,3,sizeof(double),cmpd);
    printf("bbench: B=%d batched layers %.1f ms + %d lm_head %.1f ms = %.1f ms (%.2f decode steps for %d tokens)\n",B,tb[2]*1e3,B,tl[2]*1e3,(tb[2]+tl[2])*1e3,(tb[2]+tl[2])/d1,B); fflush(stdout); } }
/* --kbench L: time single decode kernels of layer L on the real loaded weights (run with KUDA_VK_PROF=1; KBENCH_N launches, default 3000 so the ondemand GPU clock is at 690 MHz).
   Separates "engine memory layout" from "kernel order" when a kernel is slower in the engine than in its synthetic test. */
static void run_kbench(int L){
  Layer*y=&LY[L]; int N=getenv("KBENCH_N")?atoi(getenv("KBENCH_N")):3000, z=0, rpe1=FFE,K1=E,rpe2=E,K2=FFE,xs0=0,xs1=FFE,ns=NUSED; float sc1=1.0f; (void)sc1;
  CUdeviceptr gu=y->gu,dn=y->dn; int es1=(int)(y->eb1/16),es2=y->tdn==14?(int)(E*(FFE/256)):(int)(y->eb2/16),mstride=(int)(tbytes(y->tg)/16);
  CUfunction fg=y->tgu==12?F_k4:F_k5, fd=y->tdn==13?F_d5:y->tdn==14?F_k6:F_d4; CUdeviceptr x=dMIX;
  int*ids=malloc((size_t)N*NUSED*4); srand(7); for(int i=0;i<N;i++) for(int s=0;s<NUSED;s++){ int e,dup; do{ e=rand()%NEXP; dup=0; for(int t=0;t<s;t++) dup|=ids[i*NUSED+t]==e; }while(dup); ids[i*NUSED+s]=e; }
  CUdeviceptr dids=dalloc((size_t)N*NUSED*4); CHECK(kuMemcpyHtoD(dids,ids,(size_t)N*NUSED*4)); free(ids);
  printf("kbench layer %d (%s, gate/up type %d, down type %d): phases A..F below, read the KUDA_VK_PROF table per phase\n",L,y->gdn?"GDN":"QSA",y->tgu,y->tdn); fflush(stdout);
  const char*ph=getenv("KBENCH_PHASE"); char P=ph?ph[0]:'A';
  for(int i=0;i<N;i++){ CUdeviceptr id1=dids, idn=dids+(size_t)(i%N)*NUSED*4;
    switch(P){
    case 'A': if(y->gdn) gemv_q8(y->w_out,dFIN,dBO,E,4096); else gemv_q8(y->w_o,dGATE,dBO,E,4096); break;           /* out projection alone */
    case 'B': LAUNCH(fg,(NUSED*2*FFE+MOE_GU_RPW-1)/MOE_GU_RPW,MOE_GU_TH,&gu,&id1,&x,&dGU8,&rpe1,&K1,&es1,&xs0,&ns,&mstride); break;   /* gate+up, same 8 experts */
    case 'C': LAUNCH(fg,(NUSED*2*FFE+MOE_GU_RPW-1)/MOE_GU_RPW,MOE_GU_TH,&gu,&idn,&x,&dGU8,&rpe1,&K1,&es1,&xs0,&ns,&mstride); break;   /* gate+up, new experts each launch */
    case 'D': LAUNCH(fd,(NUSED*E+MOE_DN_RPW-1)/MOE_DN_RPW,MOE_DN_TH,&dn,&id1,&dHH,&dY9,&rpe2,&K2,&es2,&xs1,&ns,&z); break;            /* down, same experts */
    case 'E': LAUNCH(fd,(NUSED*E+MOE_DN_RPW-1)/MOE_DN_RPW,MOE_DN_TH,&dn,&idn,&dHH,&dY9,&rpe2,&K2,&es2,&xs1,&ns,&z); break;            /* down, new experts each launch */
    case 'F': gemv_tk(y->hca.wdi,dXN,dLI,260,HC*E); break;
    case 'G': { int zoff=8192; float eps=EPS; CUdeviceptr ao=dATT,yy=dY,np=y->gnorm,fin=dFIN; LAUNCH(F_gdn_post,32,64,&ao,&yy,&np,&fin,&zoff,&z,&z,&z,&z,&eps); gemv_q8(y->w_out,dFIN,dBO,E,4096); } break;  /* decode order: gdn_post -> out proj */
    case 'H': { int e=E,hc=HC; CUdeviceptr xx=dX,xn=dXN,pad=dPAD; LAUNCH(F_norm,HC,64,&xx,&y->hca.norm,&xn,&pad,&e,&hc,&z,&z,&z,&EPS); gemv_tk(y->hca.wdi,dXN,dLI,260,HC*E); } break;  /* hc_norm -> down_inject */
    case 'J': { static const int gl[4]={0,1,2,4}; Layer*q=&LY[gl[i&3]]; gemv_q8(q->w_out,dFIN,dBO,E,4096); } break;  /* out proj rotating over 4 GDN layers (cold weights, as in decode) */
    case 'K': { static const int gl[4]={0,1,2,4}; Layer*q=&LY[gl[i&3]]; gemv_tk(q->hca.wdi,dXN,dLI,260,HC*E); } break;
    case 'L': { int ba=12288,zoff=8192; float eps=EPS; CUdeviceptr yy=dY,st=y->state,ao=dATT,fin=dFIN,np=y->gnorm; LAUNCH(F_gdn_delta,GDN_DELTA_WG,64,&yy,&st,&ao,&yy,&ba,&z,&z,&z,&z,&eps);
      LAUNCH(F_gdn_post,32,64,&ao,&yy,&np,&fin,&zoff,&z,&z,&z,&z,&eps); gemv_q8(y->w_out,dFIN,dBO,E,4096); } break;  /* gdn_delta -> gdn_post -> out proj */
    case 'M': { int ba=12288; float eps=EPS; CUdeviceptr yy=dY,st=y->state,ao=dATT; LAUNCH(F_gdn_delta,GDN_DELTA_WG,64,&yy,&st,&ao,&yy,&ba,&z,&z,&z,&z,&eps); } break;  /* gdn_delta alone */
    case 'I': { int e=E,hc=HC; CUdeviceptr xx=dX,xn=dXN,pad=dPAD; LAUNCH(F_norm,HC,64,&xx,&y->hca.norm,&xn,&pad,&e,&hc,&z,&z,&z,&EPS); gemv_q8(y->w_out,dFIN,dBO,E,4096); } break;  /* tiny unrelated kernel -> out proj */                                                                          /* hc down_inject */
    }
    if(i%64==63) CHECK(kuCtxSynchronize()); }
  CHECK(kuCtxSynchronize()); printf("kbench phase %c done\n",P); }
static void*rdfile(const char*dir,const char*name,size_t*n){ char p[512]; snprintf(p,sizeof p,"%s/%s",dir,name); FILE*f=fopen(p,"rb"); if(!f) return 0; fseek(f,0,SEEK_END); long sz=ftell(f); fseek(f,0,SEEK_SET); void*b=malloc(sz); if(fread(b,1,sz,f)!=(size_t)sz) exit(3); fclose(f); if(n)*n=sz; return b; }
int main(int argc,char**argv){
  if(argc<4){ fprintf(stderr,"usage: q4e MODEL IMAGE --ids a,b,c [--gen N] [--layers NL] [--check DIR] [--stream-from L] [--cap-gb G]\n"); return 2; }
  int ntok=0,gen=0; const char*KLDFILES[8]; int NKLD=0,KLDCH=0,BBENCH=0,KBENCH=0,KLDBOTH=0; for(int i=3;i<argc;i++){ if(!strcmp(argv[i],"--ids")){ char*s=strdup(argv[++i]); for(char*t=strtok(s,",");t;t=strtok(0,",")) TOKS[ntok++]=atoi(t); } else if(!strcmp(argv[i],"--gen")) gen=atoi(argv[++i]); else if(!strcmp(argv[i],"--layers")) NLAYERS=atoi(argv[++i]);
    else if(!strcmp(argv[i],"--check")) CHECKDIR=argv[++i]; else if(!strcmp(argv[i],"--stream-from")) STREAM_FROM=atoi(argv[++i]); else if(!strcmp(argv[i],"--nobatch")) NOBATCH=1; else if(!strcmp(argv[i],"--nogroup")) NOGROUP=1; else if(!strcmp(argv[i],"--cmp")) CMPL=atoi(argv[++i]); else if(!strcmp(argv[i],"--bbench")) BBENCH=1; else if(!strcmp(argv[i],"--kbench")) KBENCH=atoi(argv[++i])+1; else if(!strcmp(argv[i],"--kld-both")) KLDBOTH=1; else if(!strcmp(argv[i],"--kld")&&NKLD<8) KLDFILES[NKLD++]=argv[++i]; else if(!strcmp(argv[i],"--kld-chunks")) KLDCH=atoi(argv[++i]); else if(!strcmp(argv[i],"--cap-gb")) CAPBYTES=(size_t)(atof(argv[++i])*1024*1024*1024); }
  double t0=now(); gguf_open(argv[1]);
  if(getenv("Q4E_DN_RPW")) MOE_DN_RPW=atoi(getenv("Q4E_DN_RPW")); if(getenv("Q4E_DN_TH")) MOE_DN_TH=atoi(getenv("Q4E_DN_TH"));
  { char*e=getenv("Q4E_MEMFLOOR_GB"); if(e) MEMFLOOR_KB=(long)(atof(e)*1048576); double need=CAPBYTES/1073741824.0; if(need>21.8) need=21.8; double nl=1.4+0.52*NLAYERS; /* measured: 8 layers 4.85, 16 layers 8.87, 40 layers 21.6 GiB */ if(nl<need) need=nl; mem_guard_start(need,3.0); } TEMB=tget("token_embd.weight"); PLE_TBL=tget("per_layer_token_embd.weight");
  CHECK(kuInit(0)); CUdevice dev; CHECK(kuDeviceGet(&dev,0)); CUcontext ctx; CHECK(kuCtxCreate(&ctx,0,dev)); CHECK(kuModuleLoad(&MOD,argv[2]));
  #define GF(var,name) CHECK(kuModuleGetFunction(&var,MOD,name))
  GF(F_norm,"hc_norm"); GF(F_gemv_tk,"q8_0p_gemv_tk"); GF(F_gate_mix,"hc_gate_mix"); GF(F_combine,"hc_combine"); GF(F_q8,"q8_0p_gemv"); GF(F_q8s2,"q8_0p_gemv_s2"); GF(F_gdn_pre,"gdn_pre"); GF(F_gdn_delta,"gdn_delta"); GF(F_gdn_post,"gdn_post");
  GF(F_qsa_prep,"qsa_prep"); GF(F_attn,"attention_decode_gqa"); GF(F_qsa_gate,"qsa_gate"); GF(F_router,"gemv"); GF(F_topk,"router_topk"); GF(F_act,"moe_act"); GF(F_comb,"moe_combine"); GF(F_k4,"q4k_moe_gemv"); GF(F_k5,"q5k_moe_gemv"); GF(F_k6,"q6k_moe_gemv"); GF(F_d4,"q4k_moe_dn"); GF(F_argmax,"argmax"); GF(F_d5,"q5k_moe_dn"); GF(F_quant,"q8_quant"); GF(F_bucket,"moe_bucket"); GF(F_mgu4,"moe_q4_gu_i8"); GF(F_mgu5,"moe_q5_gu_i8"); GF(F_mdn5,"moe_q5_dn_i8"); GF(F_mdn6,"moe_q6_dn_i8"); GF(F_mixout,"hc_mix_out"); GF(F_router_b,"router_b"); GF(F_gdn_pre_b,"gdn_pre_b"); GF(F_gdn_delta_b,"gdn_delta_b"); GF(F_gemm,"q8_0p_gemm_i8"); 
  RT=malloc((size_t)MAXCTX*64*4); for(int p=0;p<MAXCTX;p++) for(int i=0;i<32;i++){ double th=p*pow(1e7,-2.0*i/64); RT[p*64+2*i]=(float)cos(th); RT[p*64+2*i+1]=(float)sin(th); }
  bX=dalloc((size_t)BMAX*HC*E*4); bXN=dalloc((size_t)BMAX*HC*E*4); bLI=dalloc((size_t)BMAX*512*4); bMIX=dalloc((size_t)BMAX*E*4); bY=dalloc((size_t)BMAX*12400*4); bBO=dalloc((size_t)BMAX*E*4); bQ=dalloc((size_t)BMAX*4096*4); bATT=dalloc((size_t)BMAX*4096*4); bGATE=dalloc((size_t)BMAX*4096*4); bFIN=dalloc((size_t)BMAX*4096*4); bLG=dalloc((size_t)BMAX*272*4); bID=dalloc((size_t)BMAX*64); bW=dalloc((size_t)BMAX*64);
  bGU8=dalloc((size_t)BMAX*2*NUSED*FFE*4); bSGU=dalloc((size_t)BMAX*2*FFE*4); bHH=dalloc((size_t)BMAX*9*FFE*4); bY9=dalloc((size_t)BMAX*9*E*4); bFFN=dalloc((size_t)BMAX*E*4); dXQ=dalloc((size_t)BMAX*(8192/256*88)*4+256); bGT=dalloc((size_t)BMAX*8192*4); bLST=dalloc((size_t)(256+256*BMAX)*4); dXQ2=dalloc((size_t)BMAX*9*176*4+256); dPAD=dalloc(64); dPART=dalloc((248320/AM_PER+1)*8); dARG=dalloc(64); dLOG=dalloc(248320*4); dEMB=dalloc(2048*4); dKEY=dalloc(8192*4); dVAL=dalloc(2048*4); HOSTX=malloc((size_t)BMAX*HC*E*4); bind(0);
  { const TI*a[1]={tget("output.weight")}; w_lm=up_q8(a,1); } w_head_norm=up_f32(tget("output_hc_norm.weight")); w_head_dn=up_q8_1(tget("output_hc_down.weight")); w_head_up=up_q8_1(tget("output_hc_up.weight"));
  { TI*k=tgetf(PLE_LAYER,"ple_key.weight"),*v=tgetf(PLE_LAYER,"ple_value.weight"); PLE_WK=up_q8_1(k); PLE_WV=up_q8_1(v);
    #define HF(var,suffix,n) var=malloc((n)*4); memcpy(var,tdata(tgetf(PLE_LAYER,suffix)),(n)*4)
    HF(PLE_NK,"ple_norm_key.weight",8192); HF(PLE_NQ,"ple_norm_query.weight",8192); HF(PLE_NC,"ple_norm_conv.weight",8192);
    { const uint16_t*b=(const uint16_t*)tdata(tgetf(PLE_LAYER,"ple_conv1d.weight")); PLE_CW=malloc(8192*4*4); for(int i=0;i<8192*4;i++){ uint32_t u=(uint32_t)b[i]<<16; memcpy(&PLE_CW[i],&u,4); } }
    PLE_HIST=calloc(10*8192,4); }
  size_t exp_bytes=0; for(int L=0;L<NLAYERS;L++){ exp_bytes+=tbytes(tgetf(L,"ffn_gate_exps.weight"))*2+tbytes(tgetf(L,"ffn_down_exps.weight")); }
  stg_gu=dalloc((size_t)NUSED*tbytes(tgetf(0,"ffn_gate_exps.weight"))/NEXP*2+1); stg_dn=dalloc((size_t)NUSED*tbytes(tgetf(0,"ffn_down_exps.weight"))/NEXP+1);
  { uint64_t a,b; range_of(PLE_TBL,&a,&b); madvise(MAP+a,b-a,MADV_RANDOM); range_of(TEMB,&a,&b); madvise(MAP+a,b-a,MADV_RANDOM); }
  pthread_t rat; RA_NL=NLAYERS; pthread_create(&rat,0,ra_thread,0);
  for(int L=0;L<NLAYERS;L++){ LOAD_AT=L; size_t need=tbytes(tgetf(L,"ffn_gate_exps.weight"))*2+tbytes(tgetf(L,"ffn_down_exps.weight")); int stream=L>=STREAM_FROM;
    /* automatic: stream the layer if keeping it would push past the cap, leaving room for the layers that remain dense-only */
    if(!stream&&STREAM_FROM==NLAY&&DEVBYTES+need+(size_t)(NLAYERS-L)*60000000ul>CAPBYTES) stream=1;
    load_layer(L,stream); if(!stream) layer_io(L,1); if(L%8==7||L==NLAYERS-1) printf("loaded layer %d, device %.2f GiB, %.1f s\n",L,DEVBYTES/1073741824.0,now()-t0); fflush(stdout); }
  LOAD_AT=NLAYERS; pthread_join(rat,0);
  int nstream=0; for(int L=0;L<NLAYERS;L++) nstream+=LY[L].streamed; printf("streamed expert layers: %d of %d; device bytes %.2f GiB; load %.1f s\n",nstream,NLAYERS,DEVBYTES/1073741824.0,now()-t0);
  if(NKLD){ if(NLAYERS!=NLAY) fprintf(stderr,"WARNING: kld with %d of %d layers is meaningless except as a smoke test\n",NLAYERS,NLAY); int nb0=NOBATCH; int*toks0=malloc(sizeof TOKS); memcpy(toks0,TOKS,sizeof TOKS);
    for(int f=0;f<NKLD;f++) for(int pass=0;pass<2;pass++){ if(pass==1&&!KLDBOTH) break; if(KLDBOTH) NOBATCH=pass; K_nll=K_nllb=K_kld=K_pd2=K_maxpd=0; K_n=K_same=0; K_kldmax=0; memset(K_bk,0,sizeof K_bk); memset(K_bn,0,sizeof K_bn); memset(K_bs,0,sizeof K_bs); run_kld(KLDFILES[f],KLDCH); }
    memcpy(TOKS,toks0,sizeof TOKS); free(toks0);
    NOBATCH=nb0; KLD_ON=0; reset_state(); printf("mem guard: lowest MemAvailable during kld %.2f GiB\n",MEM_MIN_KB/1048576.0); if(!ntok){ CHECK(kuCtxDestroy(ctx)); return 0; } }
  if(CHECKDIR){ REFL=calloc(NLAY,sizeof(float*)); for(int L=0;L<NLAYERS;L++){ char n[64]; snprintf(n,sizeof n,"hc_combine-%d.0.f32",L); REFL[L]=rdfile(CHECKDIR,n,0); } }
  float *ref_lg=CHECKDIR?rdfile(CHECKDIR,"result_output.0.f32",0):0;
  int cur=-1; double tg=0; int nprompt=ntok; NPROMPT=ntok; float*lg=0; double tp0=now();
  int anystream=0; for(int L=0;L<NLAYERS;L++) anystream|=LY[L].streamed;
  if(!NOBATCH&&!anystream){ for(int t=0;t<nprompt;){ int B=nprompt-t<BMAX?nprompt-t:BMAX; int last=(t+B==nprompt); cur=step_batch(t,B,last,&lg);
      if(CHECKDIR&&lg&&ref_lg&&last){ double md=0,mr=0; int br=0; for(int i=0;i<248320;i++){ double d=fabs(lg[i]-ref_lg[i]); if(d>md)md=d; if(fabs(ref_lg[i])>mr)mr=fabs(ref_lg[i]); if(ref_lg[i]>ref_lg[br]) br=i; } printf("tok %2d logits: max|d| %.3e (max %.3e) top1 ours %d llama.cpp %d\n",t+B-1,md,mr,cur,br); }
      t+=B; } }
  else
  for(int t=0;t<nprompt;t++){ double s=now(); int last=(t==nprompt-1); cur=step(t,last,t,&lg); (void)s;
    if(CHECKDIR&&lg&&ref_lg&&last){ double md=0,mr=0; int ba=0,br=0; const float*r=ref_lg; for(int i=0;i<248320;i++){ double d=fabs(lg[i]-r[i]); if(d>md)md=d; if(fabs(r[i])>mr)mr=fabs(r[i]); if(r[i]>r[br]) br=i; } printf("tok %2d logits: max|d| %.3e (max %.3e) top1 ours %d llama.cpp %d\n",t,md,mr,cur,br); (void)ba; } }
  { double tp=now()-tp0; printf("prefill %d tokens %.3f s = %.2f tok/s (expert streaming %.3f s)\n",nprompt,tp,nprompt/tp,T_STREAM); }
  printf("prompt done, next token %d\n",cur); int pos=nprompt; T_STREAM=0; memset(HT,0,sizeof HT);
  for(int g=0;g<gen;g++){ TOKS[pos]=cur; double s=now(); cur=step(pos,1,pos,0); tg+=now()-s; printf("gen %d: id %d\n",g,cur); fflush(stdout); pos++; }
  if(BBENCH) run_bbench(pos);
  if(KBENCH){ run_kbench(KBENCH-1); }
  printf("mem guard: lowest MemAvailable during run %.2f GiB\n",MEM_MIN_KB/1048576.0);
  if(gen&&HT[5]>0) printf("host per step (ms): ple sync wait %.2f, ple host %.2f, final sync wait %.2f, logits readback %.2f, argmax %.2f\n",HT[0]/HT[5]*1e3,HT[1]/HT[5]*1e3,HT[2]/HT[5]*1e3,HT[3]/HT[5]*1e3,HT[4]/HT[5]*1e3);
  if(gen) printf("decode %.2f tok/s (%d tokens, %.3f s; expert streaming %.3f s)\n",gen/tg,gen,tg,T_STREAM);
  CHECK(kuCtxDestroy(ctx)); return 0; }
