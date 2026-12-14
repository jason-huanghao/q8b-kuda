/* q4e: qwen4exp (35B-A3B hybrid GDN + QSA + hyper-connections + MoE) decode engine on KUDA/Vulkan (Turnip), batch-1, one token at a time.
 *   q4e MODEL.gguf IMAGE.q8b --ids 1,2,3 [--gen N] [--layers NL] [--check DUMPDIR] [--stream-from L] [--cap-gb G]
 * Prompt tokens are run through the same decode path one by one.  Every kernel was validated individually against fp64 references (RESULTS.md steps 7-10).
 * Contexts up to 32768 (--ctx); QSA sparse selection and the PLE layer run on the GPU (steps 34-35); MTP block with --mtp; tokenization outside. */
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
#include "q6_0p.h"
#include "q6k_repack.h"
#include "iq_repack.h"
#define CHECK(c) do{ CUresult r_=(c); if(r_){ const char*s_=0; kuGetErrorString(r_,&s_); fprintf(stderr,"%s:%d %s (%d)\n",__FILE__,__LINE__,s_?s_:"err",r_); exit(1); } }while(0)
#define E 2048
#define HC 4
#define NLAY 40
static int MAXCTX=2048;   /* KV cache positions (--ctx N, up to CTX_LIMIT) */
#ifdef KV_F32
enum { KVB=4 };   /* A/B build only: needs the f32 kernels */
#else
enum { KVB=2 };   /* bytes per K/V element: f16 cache since step 32 (qsa_prep packs, qsa_attn_part / qsa_attn_pf unpack) */
#endif
#define CTX_LIMIT 32768
#define NEXP 256
#define NUSED 8
#define FFE 512
static double now(void){ struct timespec t; clock_gettime(CLOCK_MONOTONIC,&t); return t.tv_sec+t.tv_nsec*1e-9; }
/* ---------------- GGUF ---------------- */
/* Split GGUFs (MODEL-00001-of-0000N.gguf): every shard is mapped, each tensor remembers its shard.  Dense weights in other formats than Q8_0
 * (the IQ quants carry Q6_K / Q5_K / Q4_K dense tensors) are converted to Q8_0 in RAM when they are looked up (tget), and a LoRA (--lora, llama.cpp
 * adapter GGUF) is merged into its target tensors the same way (dequantize, W += alpha/r * B A, requantize Q8_0); the copies are freed after loading. */
typedef struct { char name[96]; int nd; uint64_t dim[4]; int type; uint64_t off; int sh, otype; uint8_t*conv; int lora; } TI;
#define MAXSH 8
static TI *TS; static int NT, NSH; static uint8_t *SHMAP[MAXSH]; static uint64_t SHD0[MAXSH]; static int SHFD[MAXSH];
typedef struct { uint64_t *v; int n; } U64A;
static U64A KV_MULT, KV_VOC, KV_OFF; static int SPLIT_COUNT;
static const uint8_t *gp; static uint64_t rdu(int n){ uint64_t v=0; memcpy(&v,gp,n); gp+=n; return v; }
static void rdstr(char*o,int cap){ uint64_t n=rdu(8); int c=n<(uint64_t)cap-1?(int)n:cap-1; memcpy(o,gp,c); o[c]=0; gp+=n; }
static int tsz(int t){ static const int s[13]={1,1,2,2,4,4,4,1,0,0,8,8,8}; return s[t]; }
static void skipval(int t){ if(t==8){ uint64_t n=rdu(8); gp+=n; } else if(t==9){ int et=(int)rdu(4); uint64_t n=rdu(8); for(uint64_t i=0;i<n;i++) skipval(et); } else gp+=tsz(t); }
static float LORA_ALPHA;
static uint8_t*gguf_map(const char*path,int*fdo){ int fd=open(path,O_RDONLY); if(fd<0){ perror(path); exit(2);} struct stat st; fstat(fd,&st); uint8_t*m=mmap(0,st.st_size,PROT_READ,MAP_SHARED,fd,0); if(m==MAP_FAILED){ perror("mmap"); exit(2);} if(fdo) *fdo=fd; return m; }
/* parse one file's header; appends its tensors to TS (shard index sh), returns its data offset */
static uint64_t gguf_parse(uint8_t*map,int sh){
  gp=map; if(memcmp(gp,"GGUF",4)){ fprintf(stderr,"not gguf\n"); exit(2);} gp+=4; rdu(4); uint64_t nt=rdu(8), nkv=rdu(8); char key[128];
  for(uint64_t i=0;i<nkv;i++){ rdstr(key,128); int t=(int)rdu(4);
    U64A*dst=!strcmp(key,"qwen4exp.ple.layer_multipliers")?&KV_MULT:!strcmp(key,"qwen4exp.ple.head_vocab_sizes")?&KV_VOC:!strcmp(key,"qwen4exp.ple.head_offsets")?&KV_OFF:0;
    if(dst&&t==9&&!dst->v){ int et=(int)rdu(4); uint64_t n=rdu(8); dst->v=malloc(8*n); dst->n=(int)n; for(uint64_t j=0;j<n;j++) dst->v[j]=rdu(tsz(et)); }
    else if(!strcmp(key,"split.count")&&t<8&&tsz(t)) SPLIT_COUNT=(int)rdu(tsz(t));
    else if(!strcmp(key,"adapter.lora.alpha")&&t==6){ uint32_t u=(uint32_t)rdu(4); memcpy(&LORA_ALPHA,&u,4); }
    else skipval(t); }
  TS=realloc(TS,(NT+nt)*sizeof(TI)); memset(TS+NT,0,nt*sizeof(TI));
  for(uint64_t i=0;i<nt;i++){ TI*t=&TS[NT+i]; rdstr(t->name,96); t->nd=(int)rdu(4); for(int d=0;d<t->nd;d++) t->dim[d]=rdu(8); t->type=t->otype=(int)rdu(4); t->off=rdu(8); t->sh=sh; }
  NT+=(int)nt; return ((uint64_t)(gp-map)+31)/32*32; }
static void gguf_open(const char*path){
  SHMAP[0]=gguf_map(path,&SHFD[0]); SPLIT_COUNT=0; SHD0[0]=gguf_parse(SHMAP[0],0); NSH=1;
  if(SPLIT_COUNT>1){ const char*p=strstr(path,"-00001-of-"); if(!p||SPLIT_COUNT>MAXSH){ fprintf(stderr,"%s: split.count %d but the name is not *-00001-of-*.gguf\n",path,SPLIT_COUNT); exit(2); }
    for(int s=1;s<SPLIT_COUNT;s++){ char q[1024]; snprintf(q,sizeof q,"%s",path); char nb[8]; snprintf(nb,sizeof nb,"%05d",s+1); memcpy(q+(p-path)+1,nb,5);
      SHMAP[s]=gguf_map(q,&SHFD[s]); SHD0[s]=gguf_parse(SHMAP[s],s); NSH++; }
    printf("split GGUF: %d shards, %d tensors\n",NSH,NT); } }
static size_t tbytes_t(int type,const TI*t){ uint64_t n=1; for(int d=0;d<t->nd;d++) n*=t->dim[d]; switch(type){ case 0: return n*4; case 1: case 30: return n*2; case 2: return n/32*18; case 6: return n/32*22; case 8: return n/32*34;
    case 10: return n/256*84; case 11: return n/256*110; case 12: return n/256*144; case 13: return n/256*176; case 14: return n/256*210;
    case 16: return n/256*66; case 17: return n/256*74; case 18: return n/256*98; case 21: return n/256*110; case 22: return n/256*82; case 23: return n/256*136; } fprintf(stderr,"%s: type %d\n",t->name,type); exit(2); }
static size_t tbytes(const TI*t){ return tbytes_t(t->type,t); }
static const uint8_t*tdata(const TI*t){ return t->conv?t->conv:SHMAP[t->sh]+SHD0[t->sh]+t->off; }
static void conv_q8(TI*t);   /* below the host helpers */
static int conv_wanted(const TI*t){ if(t->conv||t->nd!=2) return 0; if(strstr(t->name,"_exps")||!strcmp(t->name,"token_embd.weight")||!strcmp(t->name,"per_layer_token_embd.weight")) return 0;
  return t->lora||t->otype==12||t->otype==13||t->otype==14||t->otype==2||t->otype==6; }
static TI*tget(const char*name){ for(int i=0;i<NT;i++) if(!strcmp(TS[i].name,name)){ if(conv_wanted(&TS[i])) conv_q8(&TS[i]); return &TS[i]; } fprintf(stderr,"tensor %s not found\n",name); exit(2); }
static void conv_free(int L){ for(int i=0;i<NT;i++){ TI*t=&TS[i]; if(t->conv&&(L<0||(!strncmp(t->name,"blk.",4)&&atoi(t->name+4)==L))){ free(t->conv); t->conv=0; t->type=t->otype; } } }
static int LOFF;   /* debug Q4E_LOFF=k: engine layer L loads blk.(L+k) (output meaningless; per-call checks of later layers' weights with --layers 16) */
static TI*tgetf(int L,const char*suffix){ char n[128]; snprintf(n,sizeof n,"blk.%d.%s",L<NLAY&&strncmp(suffix,"ple_",4)?L+LOFF:L,suffix); return tget(n); }
static int thas(int L,const char*suffix){ char n[128]; snprintf(n,sizeof n,"blk.%d.%s",L<NLAY?L+LOFF:L,suffix); for(int i=0;i<NT;i++) if(!strcmp(TS[i].name,n)) return 1; return 0; }
/* load-time I/O: a reader thread pulls layer L+1's tensors into the page cache (readahead) while layer L is copied/repacked;
 * after a layer is on the device its file pages are dropped so the page cache does not push GPU buffers / other processes to swap.
 * The big randomly-read tables (PLE n-gram table, token embedding) get MADV_RANDOM so runtime lookups fault single pages. */
static int blk_of(const char*n){ return strncmp(n,"blk.",4)?-1:atoi(n+4); }
static void range_of(const TI*t,uint64_t*a,uint64_t*b){ uint64_t s=SHD0[t->sh]+t->off, e=s+tbytes_t(t->otype,t); *a=s&~4095ull; *b=e; }   /* file range (original type) */
static void tmadvise(const TI*t,int adv){ uint64_t a,b; range_of(t,&a,&b); madvise(SHMAP[t->sh]+a,b-a,adv); }
static void layer_io(int L,int drop){ for(int i=0;i<NT;i++){ if(blk_of(TS[i].name)!=L) continue; uint64_t a,b; range_of(&TS[i],&a,&b); int fd=SHFD[TS[i].sh];
    if(drop){ madvise(SHMAP[TS[i].sh]+a,b-a,MADV_DONTNEED); posix_fadvise(fd,a,b-a,POSIX_FADV_DONTNEED); } else readahead(fd,a,b-a); } }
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
static uint16_t f2h_rn(float f); static float h2f(uint16_t h);
/* step C: Q8_0 rows -> 6-bit q6_0p (port/q6_0p.h), requantized at load in RAM (never written to disk); least-squares fp16 scale per 32 weights
 * over a small search around amax/32.  8 host threads.  Q4E_DENSE6=1 uses it for the GDN in-projection, QSA qkv and both out-projections. */
static int DENSE6,DENSE6_NPU8; static double Q6_LOAD_S; static double Q6_SSE,Q6_SS8;
static void q6_block(const float*w,uint8_t*unit,int b,double*sse){
  float amax=0,mx=0; for(int j=0;j<32;j++) if(fabsf(w[j])>amax){ amax=fabsf(w[j]); mx=w[j]; }
  int8_t best_q[32]; float bestd=0; double best=1e300;
  if(amax>0) for(int is=-4;is<=4;is++){ float iscale=-(32.0f+0.25f*is)/mx; double sw=0,sq=0; int q[32];
      for(int j=0;j<32;j++){ int qq=(int)lrintf(w[j]*iscale); q[j]=qq<-32?-32:qq>31?31:qq; sw+=(double)w[j]*q[j]; sq+=(double)q[j]*q[j]; }
      if(sq<=0) continue; float d=h2f(f2h_rn((float)(sw/sq))); if(d==0) continue; double e=0; int8_t qb[32];
      for(int j=0;j<32;j++){ int qq=(int)lrintf(w[j]/d); qq=qq<-32?-32:qq>31?31:qq; qb[j]=(int8_t)qq; double r=w[j]-d*qq; e+=r*r; }
      if(e<best){ best=e; bestd=d; memcpy(best_q,qb,32); } }
  if(best==1e300){ best=0; bestd=0; memset(best_q,0,32); }
  *sse+=best; q6_0p_put_block(unit,b,f2h_rn(bestd),best_q); }
static const uint8_t*Q6_SRC; static uint8_t*Q6_DST; static size_t Q6_NB; static double Q6_TSSE[8],Q6_TSS8[8];
static void deq_row(int type,const uint8_t*p,int K,float*y);
static const TI*Q6_RAWT; static size_t Q6_R0,Q6_NR;   /* requantize rows Q6_R0.. of a tensor from its file type (Q6_K / Q5_K ...) instead of the Q8_0 copy */
static void*q6_worker(void*a){ long k=(long)a; double sse=0,ss=0;
  if(Q6_RAWT){ const TI*t=Q6_RAWT; int K=(int)t->dim[0],nb=K/32; size_t ib=tbytes_t(t->otype,t)/t->dim[1]; const uint8_t*src=SHMAP[t->sh]+SHD0[t->sh]+t->off; float*w=malloc((size_t)K*4);
    for(size_t r=k;r<Q6_NR;r+=8){ deq_row(t->otype,src+(Q6_R0+r)*ib,K,w); for(int j=0;j<K;j++) ss+=(double)w[j]*w[j];
      for(int j=0;j<nb;j++){ size_t b=r*nb+j; q6_block(w+32*j,Q6_DST+(b/8)*208,(int)(b%8),&sse); } }
    free(w); Q6_TSSE[k]=sse; Q6_TSS8[k]=ss; return 0; }
  for(size_t b=k;b<Q6_NB;b+=8){ const uint8_t*q=Q6_SRC+b*34; uint16_t h; memcpy(&h,q,2); float d8=h2f(h),w[32]; for(int j=0;j<32;j++){ w[j]=d8*(int8_t)q[2+j]; ss+=(double)w[j]*w[j]; }
    q6_block(w,Q6_DST+(b/8)*208,(int)(b%8),&sse); }
  Q6_TSSE[k]=sse; Q6_TSS8[k]=ss; return 0; }
static CUdeviceptr up_q6(const TI**ts,int n){ double t0=now(); size_t tot=0; for(int i=0;i<n;i++){ if(ts[i]->type!=8||tbytes(ts[i])%272){ fprintf(stderr,"bad q8 tensor %s\n",ts[i]->name); exit(2);} tot+=tbytes(ts[i])/272*208; }
  CUdeviceptr p=dalloc(tot); size_t at=0; const size_t CHB=8*65536; uint8_t*tmp=malloc(CHB/8*208);   /* CHB Q8_0 blocks per chunk */
  for(int i=0;i<n;i++){ size_t nbk=tbytes(ts[i])/34, bpr=ts[i]->dim[0]/32; Q6_RAWT=ts[i]->otype!=8&&!ts[i]->lora?ts[i]:0;   /* a LoRA-merged tensor uses its merged Q8_0 copy */
    for(size_t o=0;o<nbk;o+=CHB){ size_t c=nbk-o<CHB?nbk-o:CHB; Q6_SRC=tdata(ts[i])+o*34; Q6_DST=tmp; Q6_NB=c; Q6_R0=o/bpr; Q6_NR=c/bpr;
      pthread_t th[8]; for(long k=0;k<8;k++) pthread_create(&th[k],0,q6_worker,(void*)k); for(int k=0;k<8;k++){ pthread_join(th[k],0); Q6_SSE+=Q6_TSSE[k]; Q6_SS8+=Q6_TSS8[k]; }
      CHECK(kuMemcpyHtoD(p+at,tmp,c/8*208)); at+=c/8*208; } }
  Q6_RAWT=0; free(tmp); Q6_LOAD_S+=now()-t0; return p; }
/* ---------------- model structures ---------------- */
typedef struct { CUdeviceptr norm,wdi,wup; } HCW;
typedef struct {
  int gdn, streamed, cur, q6, iqg, iqd; HCW hca,hcf;   /* iqg / iqd: gate+up / down experts are IQ types (iq_repack.h layout, table in front) */   /* q6 (step C): w_qkvzba / w_out / w_qkv / w_o are q6_0p */   /* cur: which half of the double-buffered GDN state / conv state is current (MTP verify can undo a token) */
  CUdeviceptr w8a,w8b;   /* q6 layers: Q8_0 copies of the in- and out-projection for the NPU in prefill (the DSP has no q6_0p dequantizer); 0 = none */
  /* GDN */ CUdeviceptr w_qkvzba,w_out,gparams,gnorm,conv_state,state;
  /* QSA */ CUdeviceptr w_qkv,w_o,qparams,kv,w_idx,idx_raw,idx_pk;
  /* FFN */ CUdeviceptr router,w_gu_sh,w_dn_sh;
  CUdeviceptr gu,dn;                       /* resident experts: gate|up contiguous, down (Q6_K repacked) */
  const TI *tg,*tu,*td; int tgu,tdn,gms; size_t eb1,eb2;   /* gms: gate -> up matrix offset on the device (16-byte units); eb1/eb2: device bytes per expert */
} Layer;
static void dgemv(const Layer*y,CUdeviceptr w,CUdeviceptr x,CUdeviceptr o,int rows,int K); static void dgemv2(const Layer*ly,CUdeviceptr w,CUdeviceptr x,CUdeviceptr y,int rows,int K);
static Layer LY[NLAY+1];   /* LY[NLAY] = the MTP block (blk.40), loaded with --mtp */
#define ML NLAY
#define ST_N ((size_t)32*128*128)   /* GDN state floats per half */
#define CV_N ((size_t)8192*3)        /* conv state floats per half */
static CUdeviceptr stg_gu,stg_dn;           /* streaming staging for 8 experts */
static CUdeviceptr w_head_norm,w_head_dn,w_head_up,w_lm; static TI*TEMB;
static CUdeviceptr dX,dXN,dLI,dMIX,dY,dBO,dQ,dATT,dGATE,dFIN,dLG,dID,dW,dGU8,dSGU,dHH,dY9,dFFN,dPAD,dLOG,dEMB,dKEY,dVAL;
/* batched (prefill) buffers: BMAX tokens, the per-token globals above are views of token b (bind) */
static int BMAX=512;   /* prefill tokens per pass (env Q4E_BMAX 16..1024): experts are read once per pass */
static CUdeviceptr bX,bXN,bLI,bMIX,bY,bBO,bQ,bATT,bGATE,bFIN,bLG,bID,bW,bGU8,bSGU,bHH,bY9,bFFN,dXQ;
static CUfunction F_bucket,F_mgu4,F_mgu5,F_mdn4,F_mdn5,F_mdn6; static CUdeviceptr bLST,dXQ2; static int NOGROUP;
static CUfunction F_gemm1; static int NOK1;   /* q8_0p_gemm_k1: K = 256 GEMMs (step 29; env Q4E_NOK1 = use q8_0p_gemm_i8) */
static CUfunction F_quant,F_gemm,F_mixout,F_router_b,F_gdn_pre_b,F_gdn_delta_b; static CUdeviceptr bGT;
static CUmodule MOD; static CUfunction F_norm,F_gemv_tk,F_gate_mix,F_combine,F_q8,F_gdn_pre,F_gdn_delta,F_gdn_post,F_qsa_prep,F_attn,F_qsa_gate,F_router,F_topk,F_act,F_comb,F_k4,F_k5,F_k6;
static int GRID_UNUSED; static CUdeviceptr NUL;
#define LAUNCH(f,gx,bx,...) do{ void*a_[]={__VA_ARGS__}; CHECK(kuLaunchKernel(f,gx,1,1,bx,1,1,0,NULL,a_,NULL)); }while(0)
#define LAUNCHB(f,gx,gy,bx,...) do{ void*a_[]={__VA_ARGS__}; CHECK(kuLaunchKernel(f,gx,gy,1,bx,1,1,0,NULL,a_,NULL)); }while(0)   /* gy = tokens of a batch (workgroup y = token) */
static int PERTOK, GEMM_SWAP=1;   /* Q4E_GEMM_SWAP=0: token groups on grid y instead of x */   /* Q4E_PERTOK=1: batched prefill launches the small per-token kernels once per token (old way) */
static CUfunction F_q8s2,F_d4,F_d5,F_argmax,F_q8moe,F_v2; static CUdeviceptr dPART,dARG;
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
/* ---------------- QSA sparse selection (step 35) ----------------
 * qwen4exp's QSA layers attend only to the 512 best-scored blocks of 4 positions (plus the token's own incomplete block): llama.cpp build_qsa_sel.
 * Below 2052 positions that is every key, so the engine's earlier dense attention was right there and wrong beyond.  Per QSA layer and token:
 * indexer projections (qsa_idx_gemm), raw key to the cache and query norm + rope (qsa_idx_prep), pooled key of every completed block (qsa_idx_pool),
 * and beyond 2051 positions the scores (qsa_idx_score) and the top-512 mask (qsa_idx_select) that the tiled attention reads.  Q4E_QSA_DENSE=1: old. */
#define IDX_MASK_BYTES ((size_t)1024*256*4)
static CUfunction F_idxg,F_idxgv,F_idxgt,F_idxp,F_idxl,F_idxs,F_idxsel; static int IDXG_OLD; static int QSA_DENSE,ATT_MASK; static CUdeviceptr dIDXO,dIDXQ,dIDXS;
/* ---------------- layer loading ---------------- */
/* IQ experts: [lookup table][matrix a repacked][matrix b repacked] (port/iq_repack.h); b may be NULL */
/* IQ experts: [table][matrix a as q4x][matrix b as q4x] (port/iq_repack.h); b may be NULL.  8 host threads transcode. */
static int IQU_T; static const uint8_t*IQU_S; static uint8_t*IQU_D; static size_t IQU_N;
static void*iq_worker(void*a){ long k=(long)a; size_t ub=(size_t)8*iq_bs(IQU_T); for(size_t u=k;u<IQU_N;u+=8) iq_repack_units(IQU_T,IQU_D+u*IQX_UNIT,IQU_S+u*ub,1); return 0; }
static double IQ_LOAD_S;
static void iq_upload(int type,CUdeviceptr p,const TI*a,const TI*b){ double t0=now(); size_t tb=iq_tbl_bytes(type),ub=(size_t)8*iq_bs(type),CU=16384; uint8_t*tmp=calloc(1,CU*IQX_UNIT>tb?CU*IQX_UNIT:tb);
  iq_table(type,tmp); CHECK(kuMemcpyHtoD(p,tmp,tb)); size_t at=tb;
  for(int m=0;m<2;m++){ const TI*t=m?b:a; if(!t) break; size_t n=tbytes(t); if(n%ub){ fprintf(stderr,"%s: %zu bytes not whole 8-block units\n",t->name,n); exit(2); }
    for(size_t o=0;o<n;o+=CU*ub){ size_t c=n-o<CU*ub?n-o:CU*ub; IQU_T=type; IQU_S=tdata(t)+o; IQU_D=tmp; IQU_N=c/ub; pthread_t th[8]; for(long k=0;k<8;k++) pthread_create(&th[k],0,iq_worker,(void*)k); for(int k=0;k<8;k++) pthread_join(th[k],0);
      CHECK(kuMemcpyHtoD(p+at+o/ub*IQX_UNIT,tmp,c/ub*IQX_UNIT)); } at+=iq_dev_bytes(type,n); }
  free(tmp); IQ_LOAD_S+=now()-t0; }
static CUfunction F_iq[32],F_iqg[32]; static CUdeviceptr dXQD; static void quant_bx(CUdeviceptr x,int ldx,int K,int nvec,int silu_flag,float mul,CUdeviceptr xq); static int IQ_TH=128,IQ_WG=96,IQG_RPW,IQG_TH=64;   /* grouped prefill IQ kernels: rows per workgroup R*TH/16 and TH of gen_iq_moe_g.py (env Q4E_IQG_RPW / Q4E_IQG_TH override) */
static int iqg_rpw(int type){ return IQG_RPW?IQG_RPW:type==IQT_IQ3_S?16:8; }   /* build-vk-ops-turnip.sh: iq3_s R=4, the others R=2 */   /* gen_iq_moe.py R / TH (must match the image), workgroups (grid-stride; env Q4E_IQ_WG) */
static const char*iq_kname(int type){ switch(type){ case IQT_IQ3_S: return "iq3_s_moe_gemv"; case IQT_IQ4_XS: return "iq4_xs_moe_gemv"; case IQT_IQ2_XS: return "iq2_xs_moe_gemv"; case IQT_IQ2_S: return "iq2_s_moe_gemv"; case IQT_IQ3_XXS: return "iq3_xxs_moe_gemv"; } return 0; }
/* expert GEMV launch for one token: dn = 0 gate+up (rows rpe per slot and matrix, K), dn = 1 down */
static void exp_launch(const Layer*y,int dn,CUdeviceptr w,CUdeviceptr ids,CUdeviceptr x,CUdeviceptr o,int rpe,int K,int es,int xs,int ns,int ms){
  int type=dn?y->tdn:y->tgu; unsigned rows=(unsigned)ns*(ms?2:1)*rpe,grid,th;
  if(iq_is(type)){ unsigned rpg=8,g=(rows+rpg-1)/rpg; grid=g<(unsigned)IQ_WG?g:(unsigned)IQ_WG; th=IQ_TH; CUfunction f=F_iq[type]; if(!f){ fprintf(stderr,"%s: not in the image\n",iq_kname(type)); exit(1); }
    /* int8 activations (q8_quant records): x shared by all slots (xs 0) or one vector per slot at stride xs floats */
    int nv=xs?ns:1, rs=K/256*88; quant_bx(x,xs?xs:K,K,nv,0,0.0f,dXQD); CUdeviceptr xq=dXQD; int xsq=xs?rs:0; LAUNCH(f,grid,th,&w,&ids,&xq,&o,&rpe,&K,&es,&xsq,&ns,&ms); return; }
  CUfunction f; unsigned rw;
  if(type==8){ f=F_q8moe; rw=16; th=128; }
  else if(!dn){ f=type==12?F_k4:F_k5; rw=MOE_GU_RPW; th=MOE_GU_TH; }
  else { f=type==13?F_d5:type==14?F_k6:F_d4; rw=MOE_DN_RPW; th=MOE_DN_TH; }
  grid=(rows+rw-1)/rw; LAUNCH(f,grid,th,&w,&ids,&x,&o,&rpe,&K,&es,&xs,&ns,&ms); }
static float *RT; /* rope table */
static void load_hc(HCW*h,int L,const char*pre){ char n[64]; snprintf(n,sizeof n,"hc_%s_norm.weight",pre); h->norm=up_f32(tgetf(L,n)); snprintf(n,sizeof n,"hc_%s_down_inject.weight",pre); h->wdi=up_q8_1(tgetf(L,n)); snprintf(n,sizeof n,"hc_%s_up.weight",pre); h->wup=up_q8_1(tgetf(L,n)); }
static void load_layer(int L,int stream){
  Layer*y=&LY[L]; y->gdn=thas(L,"ssm_a"); y->streamed=stream; load_hc(&y->hca,L,"attn"); load_hc(&y->hcf,L,"ffn");
  y->q6=DENSE6&&L!=ML;
  if(y->gdn){ const TI*a[2]={tgetf(L,"attn_qkv_gate.weight"),tgetf(L,"ssm_beta_alpha.weight")}; const TI*b1[1]={tgetf(L,"ssm_out.weight")};
    if(y->q6){ y->w_qkvzba=up_q6(a,2); y->w_out=up_q6(b1,1); if(DENSE6_NPU8){ y->w8a=up_q8(a,2); y->w8b=up_q8_1(b1[0]); } } else { y->w_qkvzba=up_q8(a,2); y->w_out=up_q8_1(b1[0]); }
    const TI*c=tgetf(L,"ssm_conv1d.weight"),*dt=tgetf(L,"ssm_dt.bias"),*sa=tgetf(L,"ssm_a"); size_t nc=tbytes(c); y->gparams=dalloc(nc+tbytes(dt)+tbytes(sa)); CHECK(kuMemcpyHtoD(y->gparams,tdata(c),nc)); CHECK(kuMemcpyHtoD(y->gparams+nc,tdata(dt),tbytes(dt))); CHECK(kuMemcpyHtoD(y->gparams+nc+tbytes(dt),tdata(sa),tbytes(sa)));
    y->gnorm=up_f32(tgetf(L,"ssm_norm.weight")); y->conv_state=dalloc(2*CV_N*4); CHECK(kuMemsetD8(y->conv_state,0,2*CV_N*4)); y->state=dalloc(2*ST_N*4); CHECK(kuMemsetD8(y->state,0,2*ST_N*4)); y->cur=0; }
  else { const TI*a[3]={tgetf(L,"attn_q.weight"),tgetf(L,"attn_k.weight"),tgetf(L,"attn_v.weight")}; const TI*b1[1]={tgetf(L,"attn_output.weight")};
    if(y->q6){ y->w_qkv=up_q6(a,3); y->w_o=up_q6(b1,1); if(DENSE6_NPU8){ y->w8a=up_q8(a,3); y->w8b=up_q8_1(b1[0]); } } else { y->w_qkv=up_q8(a,3); y->w_o=up_q8_1(b1[0]); }
    size_t np=(512+(size_t)MAXCTX*64+256)*4; y->qparams=dalloc(np); const TI*qn=tgetf(L,"attn_q_norm.weight"),*kn=tgetf(L,"attn_k_norm.weight"); CHECK(kuMemcpyHtoD(y->qparams,tdata(qn),1024)); CHECK(kuMemcpyHtoD(y->qparams+1024,tdata(kn),1024)); CHECK(kuMemcpyHtoD(y->qparams+2048,RT,(size_t)MAXCTX*64*4));
    y->kv=dalloc((size_t)2*MAXCTX*512*KVB+IDX_MASK_BYTES);
    /* QSA indexer (step 35): BF16 projections [k_proj 128 | q_proj 512] x 2048, gammas after the rope table, raw and pooled key caches in f16; the selection mask sits behind the KV cache */
    const TI*ik=tgetf(L,"indexer.k_proj.weight"),*iq=tgetf(L,"indexer.q_proj.weight"); if(ik->type!=30||iq->type!=30||tbytes(ik)!=(size_t)128*E*2||tbytes(iq)!=(size_t)512*E*2){ fprintf(stderr,"layer %d: unexpected indexer tensors\n",L); exit(2); }
    y->w_idx=dalloc((size_t)640*E*2); CHECK(kuMemcpyHtoD(y->w_idx,tdata(ik),tbytes(ik))); CHECK(kuMemcpyHtoD(y->w_idx+tbytes(ik),tdata(iq),tbytes(iq)));
    { size_t go=(512+(size_t)MAXCTX*64)*4; CHECK(kuMemcpyHtoD(y->qparams+go,tdata(tgetf(L,"indexer.q_norm.weight")),512)); CHECK(kuMemcpyHtoD(y->qparams+go+512,tdata(tgetf(L,"indexer.k_norm.weight")),512)); }
    y->idx_raw=dalloc((size_t)MAXCTX*256); y->idx_pk=dalloc((size_t)(MAXCTX/4+1)*256); }
  y->router=up_f32_cat(tgetf(L,"ffn_gate_inp.weight"),tgetf(L,"ffn_gate_inp_shexp.weight"));
  { const TI*a[2]={tgetf(L,"ffn_gate_shexp.weight"),tgetf(L,"ffn_up_shexp.weight")}; y->w_gu_sh=up_q8(a,2); y->w_dn_sh=up_q8_1(tgetf(L,"ffn_down_shexp.weight")); }
  y->tg=tgetf(L,"ffn_gate_exps.weight"); y->tu=tgetf(L,"ffn_up_exps.weight"); y->td=tgetf(L,"ffn_down_exps.weight"); y->tgu=y->tg->type; y->tdn=y->td->type; y->iqg=iq_is(y->tgu); y->iqd=iq_is(y->tdn);
  if(y->tu->type!=y->tgu||(!(y->tgu==8&&y->tdn==8)&&((y->tgu!=12&&y->tgu!=13&&!y->iqg)||((y->tdn<12||y->tdn>14)&&!y->iqd)))){ fprintf(stderr,"layer %d: expert types gate/up %d down %d have no kernel\n",L,y->tgu,y->tdn); exit(1); }
  if((y->iqg||y->iqd)&&stream){ fprintf(stderr,"layer %d: IQ experts cannot be streamed (lower --ctx / close apps, or raise --cap-gb)\n",L); exit(1); }
  y->eb1=tbytes(y->tg)/NEXP; y->eb2=tbytes(y->td)/NEXP; y->gms=(int)(tbytes(y->tg)/16);
  if(y->iqg){ y->eb1=iq_dev_bytes(y->tgu,tbytes(y->tg))/NEXP; y->gms=(int)(iq_dev_bytes(y->tgu,tbytes(y->tg))/16); } if(y->iqd) y->eb2=iq_dev_bytes(y->tdn,tbytes(y->td))/NEXP;
  if(y->tgu==8){ if(stream){ fprintf(stderr,"layer %d: Q8_0 experts cannot be streamed\n",L); exit(1); } const TI*a[2]={y->tg,y->tu}; y->gu=up_q8(a,2); y->dn=up_q8_1(y->td); return; }   /* MTP block: unit-planar Q8_0 */
  if(!stream){ size_t ng=tbytes(y->tg),nu=tbytes(y->tu),nd=tbytes(y->td);
    if(y->iqg){ size_t tb=iq_tbl_bytes(y->tgu); y->gu=dalloc(tb+iq_dev_bytes(y->tgu,ng)+iq_dev_bytes(y->tgu,nu)); iq_upload(y->tgu,y->gu,y->tg,y->tu); }
    else { y->gu=dalloc(ng+nu); CHECK(kuMemcpyHtoD(y->gu,tdata(y->tg),ng)); CHECK(kuMemcpyHtoD(y->gu+ng,tdata(y->tu),nu)); }
    if(y->iqd){ y->dn=dalloc(iq_tbl_bytes(y->tdn)+iq_dev_bytes(y->tdn,nd)); iq_upload(y->tdn,y->dn,y->td,0); return; }
    y->dn=dalloc(nd); if(y->tdn==14){ const size_t CH=1680*4096; uint8_t*tmp=malloc(CH); for(size_t o=0;o<nd;o+=CH){ size_t c=nd-o<CH?nd-o:CH; q6k_repack_units(tmp,tdata(y->td)+o,c/1680); CHECK(kuMemcpyHtoD(y->dn+o,tmp,c)); } free(tmp); } else CHECK(kuMemcpyHtoD(y->dn,tdata(y->td),nd)); } }
/* ---------------- host helpers ---------------- */
static float h2f(uint16_t h){ uint32_t s=(h>>15)&1,e=(h>>10)&31,m=h&1023; float v; if(!e) v=ldexpf((float)m,-24); else if(e==31) v=m?NAN:INFINITY; else v=ldexpf((float)(m+1024),(int)e-25); return s?-v:v; }
static void deq_q8_row(const uint8_t*p,int K,float*y){ for(int b=0;b<K/32;b++){ const uint8_t*q=p+b*34; uint16_t h; memcpy(&h,q,2); float d=h2f(h); for(int j=0;j<32;j++) y[b*32+j]=d*(int8_t)q[2+j]; } }
static void deq_q50_row(const uint8_t*p,int K,float*y){ for(int b=0;b<K/32;b++){ const uint8_t*q=p+b*22; uint16_t h; uint32_t qh; memcpy(&h,q,2); memcpy(&qh,q+2,4); float d=h2f(h); const uint8_t*qs=q+6;
  for(int j=0;j<16;j++){ int x0=((qs[j]&15)|(((qh>>j)<<4)&16))-16, x1=((qs[j]>>4)|((qh>>(j+12))&16))-16; y[b*32+j]=x0*d; y[b*32+j+16]=x1*d; } } }
static void deq_q40_row(const uint8_t*p,int K,float*y){ for(int b=0;b<K/32;b++){ const uint8_t*q=p+b*18; uint16_t h; memcpy(&h,q,2); float d=h2f(h); for(int j=0;j<16;j++){ y[b*32+j]=((q[2+j]&15)-8)*d; y[b*32+j+16]=((q[2+j]>>4)-8)*d; } } }
static void kq_sm(int j,const uint8_t*q,int*d,int*m){ if(j<4){*d=q[j]&63;*m=q[j+4]&63;} else {*d=(q[j+4]&15)|((q[j-4]>>6)<<4);*m=(q[j+4]>>4)|((q[j]>>6)<<4);} }
static void deq_q4k_row(const uint8_t*p,int K,float*y){ for(int b=0;b<K/256;b++,p+=144){ uint16_t h; memcpy(&h,p,2); float d=h2f(h); memcpy(&h,p+2,2); float dm=h2f(h); const uint8_t*q=p+16; int is=0;
    for(int j=0;j<256;j+=64,is+=2,q+=32){ int s0,m0,s1,m1; kq_sm(is,p+4,&s0,&m0); kq_sm(is+1,p+4,&s1,&m1); for(int l=0;l<32;l++){ *y++=d*s0*(q[l]&15)-dm*m0; } for(int l=0;l<32;l++){ *y++=d*s1*(q[l]>>4)-dm*m1; } } } }
static void deq_q5k_row(const uint8_t*p,int K,float*y){ for(int b=0;b<K/256;b++,p+=176){ uint16_t h; memcpy(&h,p,2); float d=h2f(h); memcpy(&h,p+2,2); float dm=h2f(h); const uint8_t*qh=p+16,*ql=p+48; int is=0; unsigned u1=1,u2=2;
    for(int j=0;j<256;j+=64,is+=2,ql+=32,u1<<=2,u2<<=2){ int s0,m0,s1,m1; kq_sm(is,p+4,&s0,&m0); kq_sm(is+1,p+4,&s1,&m1); for(int l=0;l<32;l++) *y++=d*s0*((ql[l]&15)+(qh[l]&u1?16:0))-dm*m0; for(int l=0;l<32;l++) *y++=d*s1*((ql[l]>>4)+(qh[l]&u2?16:0))-dm*m1; } } }
static void deq_q6k_row(const uint8_t*p,int K,float*y){ for(int b=0;b<K/256;b++,p+=210){ const uint8_t*ql=p,*qh=p+128; const int8_t*sc=(const int8_t*)(p+192); uint16_t h; memcpy(&h,p+208,2); float d=h2f(h);
    for(int n=0;n<256;n+=128,y+=128,ql+=64,qh+=32,sc+=8) for(int l=0;l<32;l++){ int is=l/16;
      y[l]=d*sc[is]*(((ql[l]&15)|((qh[l]&3)<<4))-32); y[l+32]=d*sc[is+2]*(((ql[l+32]&15)|(((qh[l]>>2)&3)<<4))-32); y[l+64]=d*sc[is+4]*(((ql[l]>>4)|(((qh[l]>>4)&3)<<4))-32); y[l+96]=d*sc[is+6]*(((ql[l+32]>>4)|(((qh[l]>>6)&3)<<4))-32); } } }
static void deq_row(int type,const uint8_t*p,int K,float*y){ switch(type){ case 0: memcpy(y,p,(size_t)K*4); return; case 2: deq_q40_row(p,K,y); return; case 6: deq_q50_row(p,K,y); return; case 8: deq_q8_row(p,K,y); return;
    case 12: deq_q4k_row(p,K,y); return; case 13: deq_q5k_row(p,K,y); return; case 14: deq_q6k_row(p,K,y); return; } fprintf(stderr,"deq_row: type %d\n",type); exit(2); }
static void quant_q8_row(const float*x,int K,uint8_t*o){ for(int b=0;b<K/32;b++,o+=34){ float amax=0; for(int j=0;j<32;j++) amax=fmaxf(amax,fabsf(x[b*32+j])); float d=amax/127.0f,id=d?1.0f/d:0; uint16_t h=f2h_rn(d); memcpy(o,&h,2); for(int j=0;j<32;j++) o[2+j]=(uint8_t)(int8_t)roundf(x[b*32+j]*id); } }
/* LoRA (--lora FILE, llama.cpp adapter GGUF: blk.N.X.weight.lora_a [K x r], .lora_b [r x rows], F16/F32): merged at conversion time */
typedef struct { const TI*a,*b; } LoraT; static LoraT LORA[64]; static int NLORA; static uint8_t*LMAP; static uint64_t LD0; static float LORA_SCALE=1.0f;
static float lget(const TI*t,size_t i){ const uint8_t*p=LMAP+LD0+t->off; if(t->type==0){ float f; memcpy(&f,p+4*i,4); return f; } uint16_t h; memcpy(&h,p+2*i,2); return h2f(h); }
static void lora_open(const char*path){ int nt0=NT; TI*ts0=TS; TS=0; NT=0; LMAP=gguf_map(path,0); LORA_ALPHA=0; LD0=gguf_parse(LMAP,0); TI*lt=TS; int nl=NT; TS=ts0; NT=nt0;
  for(int i=0;i<nl;i++){ char*s=strstr(lt[i].name,".lora_a"); if(!s) continue; char tn[96]; snprintf(tn,sizeof tn,"%.*s",(int)(s-lt[i].name),lt[i].name); char bn[100]; snprintf(bn,sizeof bn,"%s.lora_b",tn);
    const TI*b=0; for(int k=0;k<nl;k++) if(!strcmp(lt[k].name,bn)) b=&lt[k]; TI*t=0; for(int k=0;k<NT;k++) if(!strcmp(TS[k].name,tn)) t=&TS[k];
    if(!b||!t||NLORA>=64||(lt[i].type!=0&&lt[i].type!=1)||(b->type!=0&&b->type!=1)||lt[i].dim[0]!=t->dim[0]||b->dim[1]!=t->dim[1]||b->dim[0]!=lt[i].dim[1]){ fprintf(stderr,"lora: cannot apply %s\n",lt[i].name); exit(2); }
    LORA[NLORA].a=&lt[i]; LORA[NLORA].b=b; t->lora=++NLORA; }
  int r=NLORA?(int)LORA[0].a->dim[1]:1; float sc=LORA_ALPHA>0?LORA_ALPHA/r:1.0f; LORA_SCALE*=sc; printf("lora %s: %d tensors, rank %d, alpha %.1f, scale %.3f\n",path,NLORA,r,LORA_ALPHA,LORA_SCALE); }
static TI*CV_T; static uint8_t*CV_O; static double CV_S;
static void*conv_worker(void*a){ long k=(long)a; const TI*t=CV_T; int K=(int)t->dim[0],rows=(int)t->dim[1]; size_t ib=tbytes_t(t->otype,t)/rows; const uint8_t*src=SHMAP[t->sh]+SHD0[t->sh]+t->off; float*x=malloc((size_t)K*4);
  const LoraT*l=t->lora?&LORA[t->lora-1]:0; int r=l?(int)l->a->dim[1]:0;
  for(int o=(int)k;o<rows;o+=8){ deq_row(t->otype,src+(size_t)o*ib,K,x);
    if(l) for(int q=0;q<r;q++){ float bq=LORA_SCALE*lget(l->b,(size_t)o*r+q); if(bq!=0) for(int i=0;i<K;i++) x[i]+=bq*lget(l->a,(size_t)q*K+i); }
    quant_q8_row(x,K,CV_O+(size_t)o*(K/32*34)); }
  free(x); return 0; }
static void conv_q8(TI*t){ double t0=now(); if(t->dim[0]%32){ fprintf(stderr,"%s: K %d not a multiple of 32\n",t->name,(int)t->dim[0]); exit(2); }
  CV_T=t; CV_O=malloc((size_t)t->dim[1]*(t->dim[0]/32*34)); pthread_t th[8]; for(long k=0;k<8;k++) pthread_create(&th[k],0,conv_worker,(void*)k); for(int k=0;k<8;k++) pthread_join(th[k],0);
  t->conv=CV_O; t->type=8; CV_S+=now()-t0; if(t->lora) printf("lora merged into %s (type %d -> Q8_0)\n",t->name,t->otype); }
static int PLE_RB=88;   /* bytes per PLE table row: 128 weights Q5_0 (88) or Q4_0 (72) */
/* ---------------- PLE (layer 1) ---------------- */
static float *PLE_HIST;   /* [10][8192] normalized stream history ring */
static int PLE_N; static CUdeviceptr PLE_WK,PLE_WV; static float *PLE_NK,*PLE_NQ,*PLE_NC,*PLE_CW; static TI*PLE_TBL; static int PLE_LAYER=1;
static void gnorm_rows(const float*x,const float*g,float*o){ for(int s=0;s<HC;s++){ double ss=0; for(int i=0;i<E;i++) ss+=(double)x[s*E+i]*x[s*E+i]; float r=1.0f/sqrtf((float)(ss/E)+EPS); for(int i=0;i<E;i++) o[s*E+i]=x[s*E+i]*r*g[s*E+i]; } }
static void ple_rows(const int*toks,int t,uint64_t*rows /*[16]*/){   /* the 16 n-gram table rows of token t */
  const int eos=248044; uint64_t ctx[3]; int cut=0; ctx[0]=toks[t]; for(int s=1;s<3;s++){ int tk=t-s>=0?toks[t-s]:-1; cut=cut||tk<0||tk==eos; ctx[s]=cut?eos:tk; }
  for(int n=2;n<=3;n++){ uint64_t mixed=ctx[0]*KV_MULT.v[0]; for(int j=1;j<n;j++) mixed^=ctx[j]*KV_MULT.v[j]; int base=(n-2)*8; for(int g=0;g<8;g++){ int h=base+g; rows[h]=mixed%KV_VOC.v[h]+KV_OFF.v[h]; } } }
static void ple_gather(const int*toks,int t,float*emb /*[2048]*/){   /* the 16 rows of token t, dequantized (Q5_0, 128 wide) */
  uint64_t r[16]; ple_rows(toks,t,r); for(int i=0;i<16;i++) deq_row(PLE_TBL->type,tdata(PLE_TBL)+r[i]*PLE_RB,128,emb+i*128); }
/* the table (14 GB) is mostly not in RAM with the full model: ask for all rows of the batch at once, so the page faults read the SSD in parallel
 * instead of one after the other (reads only).  Env Q4E_PLE_NOPF=1 off. */
static void ple_prefetch(const int*toks,int t0,int B){ static int off=-1; if(off<0) off=getenv("Q4E_PLE_NOPF")!=0; if(off) return;
  for(int b=0;b<B;b++){ uint64_t r[16]; ple_rows(toks,t0+b,r); for(int i=0;i<16;i++){ uintptr_t a=(uintptr_t)(tdata(PLE_TBL)+r[i]*PLE_RB), pa=a&~(uintptr_t)4095; madvise((void*)pa,a+PLE_RB-pa,MADV_WILLNEED); } } }
static void ple_apply(const int*toks,int t,float*hid /*[4][2048] in/out*/,const float*dbg_chk){
  float *emb=malloc(2048*4); ple_gather(toks,t,emb);
  CHECK(kuMemcpyHtoD(dEMB,emb,2048*4)); gemv_q8(PLE_WK,dEMB,dKEY,8192,2048); gemv_q8(PLE_WV,dEMB,dVAL,2048,2048); CHECK(kuCtxSynchronize());
  float *key=malloc(8192*4),*val=malloc(2048*4),*kn=malloc(8192*4),*qn=malloc(8192*4); CHECK(kuMemcpyDtoH(key,dKEY,8192*4)); CHECK(kuMemcpyDtoH(val,dVAL,2048*4));
  gnorm_rows(key,PLE_NK,kn); gnorm_rows(hid,PLE_NQ,qn); float gate[HC]; for(int s=0;s<HC;s++){ double a=0; for(int i=0;i<E;i++) a+=(double)kn[s*E+i]*qn[s*E+i]; float sv=(float)(a/sqrt(2048.0)); float mag=sqrtf(fmaxf(fabsf(sv),1e-6f)); float sg=sv>0?1.f:sv<0?-1.f:0.f; gate[s]=1.0f/(1.0f+expf(-sg*mag)); }
  float *gated=malloc(8192*4); for(int s=0;s<HC;s++) for(int i=0;i<E;i++) gated[s*E+i]=val[i]*gate[s];
  float *cur=PLE_HIST+(size_t)(t%10)*8192; gnorm_rows(gated,PLE_NC,cur);
  float *conv=malloc(8192*4); for(int c=0;c<8192;c++){ double a=0; for(int k=0;k<4;k++){ int tt=t-(3-k)*3; if(tt>=0) a+=(double)PLE_CW[c*4+k]*PLE_HIST[(size_t)(tt%10)*8192+c]; } float v=(float)a; conv[c]=v/(1.0f+expf(-v)); }
  if(dbg_chk){ double md=0,mr=0; for(int i=0;i<8192;i++){ double d=fabs(conv[i]-dbg_chk[(size_t)t*8192+i]); if(d>md)md=d; if(fabs(dbg_chk[(size_t)t*8192+i])>mr)mr=fabs(dbg_chk[(size_t)t*8192+i]); } printf("  ple_conv_out token %d: max|d| %.3e (max %.3e)\n",t,md,mr); }
  for(int i=0;i<8192;i++) hid[i]+=gated[i]+conv[i];
  free(emb);free(key);free(val);free(kn);free(qn);free(gated);free(conv); }
/* PLE on the GPU (step 34).  ple_pre (right after the input upload, before layer 0): the host gathers the n-gram rows and launches the key / value
 * GEMVs (per token, same fp32 kernel arithmetic as before; two tokens read the weights once).  ple_apply_gpu (layer 1): ple_gate.comp and
 * ple_conv.comp do in float what ple_apply does on the host in double, with no host sync inside the step.  History ring of PLE_R positions in
 * device memory.  Q4E_PLE_HOST=1: the host path.  Q4E_PLECHK=1: run both and compare every call. */
static CUfunction F_pleg,F_plec; static int PLE_HOST,PLE_CHK,PLE_R; static CUdeviceptr dPLEP,dPLEW,dPLEKV,dPLEE; static double PLE_CHKMAX;
static void ple_init(void){ PLE_HOST=getenv("Q4E_PLE_HOST")!=0; PLE_CHK=getenv("Q4E_PLECHK")!=0; PLE_R=BMAX+16;
  dPLEP=dalloc((size_t)7*8192*4); CHECK(kuMemcpyHtoD(dPLEP,PLE_NK,8192*4)); CHECK(kuMemcpyHtoD(dPLEP+8192*4,PLE_NQ,8192*4)); CHECK(kuMemcpyHtoD(dPLEP+2*8192*4,PLE_NC,8192*4)); CHECK(kuMemcpyHtoD(dPLEP+3*8192*4,PLE_CW,(size_t)8192*4*4));
  dPLEW=dalloc((size_t)(PLE_R+BMAX)*8192*4); CHECK(kuMemsetD8(dPLEW,0,(size_t)(PLE_R+BMAX)*8192*4)); dPLEKV=dalloc((size_t)BMAX*(8192+2048)*4); dPLEE=dalloc((size_t)BMAX*2048*4); }
static void ple_pre(const int*toks,int t0,int B){
  if(PLE_HOST) return;
  static float*e; if(!e) e=malloc((size_t)BMAX*2048*4); ple_prefetch(toks,t0,B); for(int b=0;b<B;b++) ple_gather(toks,t0+b,e+(size_t)b*2048); CHECK(kuMemcpyHtoD(dPLEE,e,(size_t)B*2048*4));
  CUdeviceptr val=dPLEKV+(size_t)BMAX*8192*4; int K=2048,rk=8192,rv=2048;
  for(int b=0;b<B;b+=2){ CUdeviceptr x=dPLEE+(size_t)b*2048*4,k=dPLEKV+(size_t)b*8192*4,v=val+(size_t)b*2048*4;
    if(b+1<B){ LAUNCH(F_v2,(rk+15)/16,128,&PLE_WK,&x,&k,&rk,&K); LAUNCH(F_v2,(rv+15)/16,128,&PLE_WV,&x,&v,&rv,&K); }
    else { LAUNCH(F_q8,(rk+31)/32,128,&PLE_WK,&x,&k,&rk,&K); LAUNCH(F_q8,(rv+31)/32,128,&PLE_WV,&x,&v,&rv,&K); } } }
static void ple_apply_gpu(int t0,int B,CUdeviceptr hid){
  int R=PLE_R,voff=BMAX*8192,hs=HC*E,z=0; float eps=EPS; CUdeviceptr kv=dPLEKV,pr=dPLEP,w=dPLEW,pad=dPAD,h=hid;
  LAUNCHB(F_pleg,4,B,64,&kv,&pr,&w,&h,&t0,&R,&voff,&hs,&z,&eps);
  LAUNCHB(F_plec,32,B,64,&w,&pr,&pad,&h,&t0,&R,&z,&hs,&z,&eps); }
static float *HOSTX;
static void ple_run(const int*toks,int t0,int B,CUdeviceptr hid){   /* layer 1 input of tokens t0..t0+B-1 (hid: [B][4][2048]) */
  if(PLE_HOST){ CHECK(kuCtxSynchronize()); CHECK(kuMemcpyDtoH(HOSTX,hid,(size_t)B*HC*E*4)); for(int b=0;b<B;b++) ple_apply(toks,t0+b,HOSTX+(size_t)b*HC*E,0); CHECK(kuMemcpyHtoD(hid,HOSTX,(size_t)B*HC*E*4)); return; }
  if(!PLE_CHK){ ple_apply_gpu(t0,B,hid); return; }
  static float*a,*g; if(!a){ a=malloc((size_t)BMAX*HC*E*4); g=malloc((size_t)BMAX*HC*E*4); }
  CHECK(kuMemcpyDtoH(a,hid,(size_t)B*HC*E*4)); ple_apply_gpu(t0,B,hid); CHECK(kuMemcpyDtoH(g,hid,(size_t)B*HC*E*4));
  double md=0,mr=0; for(int b=0;b<B;b++){ ple_apply(toks,t0+b,a+(size_t)b*HC*E,0); for(size_t i=(size_t)b*HC*E;i<(size_t)(b+1)*HC*E;i++){ double d=fabs((double)a[i]-g[i]); if(d>md) md=d; if(fabs(a[i])>mr) mr=fabs(a[i]); } }
  if(md/mr>PLE_CHKMAX) PLE_CHKMAX=md/mr; printf("plechk t %d B %d: max|d| %.3e / max|ref| %.3e = %.2e (worst so far %.2e)\n",t0,B,md,mr,md/mr,PLE_CHKMAX); }
/* history of the positions n-10..n-1, for the serve snapshots (dst[(p%10)*8192] = position p) */
static void ple_hist_save(float*dst,int n){ for(int p=n>10?n-10:0;p<n;p++){ if(PLE_HOST) memcpy(dst+(size_t)(p%10)*8192,PLE_HIST+(size_t)(p%10)*8192,8192*4); else CHECK(kuMemcpyDtoH(dst+(size_t)(p%10)*8192,dPLEW+(size_t)(p%PLE_R)*8192*4,8192*4)); } }
static void ple_hist_load(const float*src,int n){ for(int p=n>10?n-10:0;p<n;p++){ if(PLE_HOST) memcpy(PLE_HIST+(size_t)(p%10)*8192,src+(size_t)(p%10)*8192,8192*4); else CHECK(kuMemcpyHtoD(dPLEW+(size_t)(p%PLE_R)*8192*4,src+(size_t)(p%10)*8192,8192*4)); } }
/* ---------------- one token ---------------- */
static int NLAYERS=NLAY, STREAM_FROM=NLAY, NPROMPT; static const char*CHECKDIR; static float **REFL;   /* reference residuals per layer [12][8192] */
static int HOSTIDS[NUSED]; static double T_STREAM;
static void ffn_block(Layer*y,int L){
  int N=257,K=E,ne=256,nuse=NUSED,nrm=1,z=0,rpe1=FFE,K1=E,rpe2=E,K2=FFE,xs0=0,xs1=FFE,ns=NUSED,sgrows=2*FFE,sdrows=E,sdK=FFE,sgK=E,shoff=256; float sc1=1.0f; CUdeviceptr x=dMIX;
  CUdeviceptr nul=0; LAUNCH(F_router,257,32,&y->router,&x,&nul,&dLG,&N,&K);
  LAUNCH(F_topk,1,64,&dLG,&dID,&dW,&dPAD,&ne,&nuse,&nrm,&z,&z,&sc1);
  CUdeviceptr gu=y->gu,dn=y->dn; size_t eb1=y->eb1,eb2=y->eb2; int es1=(int)(eb1/16),es2=y->tdn==14?(int)(E*(FFE/256)):(int)(eb2/16),mstride=y->gms;
  if(y->streamed){ double t0=now(); CHECK(kuCtxSynchronize()); CHECK(kuMemcpyDtoH(HOSTIDS,dID,NUSED*4)); gu=stg_gu; dn=stg_dn; mstride=(int)(NUSED*eb1/16); static uint8_t tmp[1680*1024];
    for(int s=0;s<NUSED;s++){ int e=HOSTIDS[s]; CHECK(kuMemcpyHtoD(gu+s*eb1,tdata(y->tg)+(size_t)e*eb1,eb1)); CHECK(kuMemcpyHtoD(gu+NUSED*eb1+s*eb1,tdata(y->tu)+(size_t)e*eb1,eb1));
      if(y->tdn==14){ if(eb2>sizeof tmp){ fprintf(stderr,"tmp too small\n"); exit(1);} q6k_repack_units(tmp,tdata(y->td)+(size_t)e*eb2,eb2/1680); CHECK(kuMemcpyHtoD(dn+s*eb2,tmp,eb2)); } else CHECK(kuMemcpyHtoD(dn+s*eb2,tdata(y->td)+(size_t)e*eb2,eb2)); }
    int seq[NUSED]; for(int s=0;s<NUSED;s++) seq[s]=s; CHECK(kuMemcpyHtoD(dID,seq,sizeof seq)); T_STREAM+=now()-t0; }
  CUfunction fg=y->tgu==8?F_q8moe:y->tgu==12?F_k4:F_k5, fd=y->tdn==8?F_q8moe:y->tdn==13?F_d5:y->tdn==14?F_k6:F_d4; unsigned rg=MOE_GU_RPW, rd=MOE_DN_RPW, thg=MOE_GU_TH, thd=MOE_DN_TH;
  if(y->tgu==8){ rg=rd=16; thg=thd=128; }   /* q8_0p_moe_gemv: 16 rows per workgroup of 128 threads */
  (void)fg; (void)fd; (void)rg; (void)rd; (void)thg; (void)thd;
  exp_launch(y,0,gu,dID,x,dGU8,rpe1,K1,es1,xs0,ns,mstride);
  gemv_q8(y->w_gu_sh,x,dSGU,sgrows,sgK);
  LAUNCH(F_act,72,64,&dGU8,&dW,&dSGU,&dHH,&z,&z,&z,&z,&z,&sc1);
  exp_launch(y,1,dn,dID,dHH,dY9,rpe2,K2,es2,xs1,ns,0);
  CUdeviceptr hh8=dHH+(size_t)NUSED*FFE*4, y8=dY9+(size_t)NUSED*E*4; gemv_q8(y->w_dn_sh,hh8,y8,sdrows,sdK);
  LAUNCH(F_comb,32,64,&dY9,&dLG,&dFFN,&dPAD,&shoff,&z,&z,&z,&z,&sc1); (void)L; }
static float *HOSTX; static int CUR_T;
static void check_resid(int L){ if(!(CHECKDIR&&L<NLAY&&REFL[L])) return; CHECK(kuCtxSynchronize()); CHECK(kuMemcpyDtoH(HOSTX,dX,HC*E*4)); double md=0,mr=0; if(L==NLAY-1){ if(CUR_T!=NPROMPT-1) return; } const float*r=REFL[L]+(L==NLAY-1?0:(size_t)CUR_T*8192); for(int i=0;i<8192;i++){ double d=fabs(HOSTX[i]-r[i]); if(d>md)md=d; if(fabs(r[i])>mr)mr=fabs(r[i]); } printf("  tok %2d layer %2d (%s) after attn: residual max|d| %.3e (max %.3e, rel %.2e)\n",CUR_T,L,LY[L].gdn?"GDN":"QSA",md,mr,md/mr); }
static CUfunction F_attp,F_attc; static CUdeviceptr dATTP; static int OLDATT,ATTCHK,ATT_NCH=32;
/* QSA decode attention for one token (also MTP verify). Default since step 32: qsa_attn_pf1 (below). Q4E_DECATT_OLD=1: split-K (qsa_attn_part: <= ATT_NCH chunks per kv head, multiple of 16 positions each; qsa_attn_comb merges them).
   Q4E_OLDATT=1: the converted single-pass kernel (one workgroup per q head). */
static CUfunction F_attpf,F_attpf1; static int DECATT_OLD; static void pfa_launch(CUfunction f,int nt,CUdeviceptr q,CUdeviceptr at,CUdeviceptr kv,int pos0,int B);
static void attn(CUdeviceptr q,CUdeviceptr kv,CUdeviceptr at,int plen){
  int H=16,KVH=2,HD=256,maxpos=MAXCTX,z=0; float sc=1.0f/16.0f; CUdeviceptr kk=kv,vv=kv+(size_t)MAXCTX*512*KVB,pp=dATTP;
  if(OLDATT){ LAUNCH(F_attn,16,64,&q,&kk,&vv,&at,&H,&KVH,&HD,&plen,&maxpos,&sc); return; }
  if(!DECATT_OLD){ pfa_launch(F_attpf1,1,q,at,kv,plen-1,1); return; }   /* step 32: qsa_attn_pf1 (one token, same layout as the prefill kernel); Q4E_DECATT_OLD=1: qsa_attn_part below */
  int ch=(plen+ATT_NCH-1)/ATT_NCH; ch=(ch+15)&~15; int nch=(plen+ch-1)/ch;
  LAUNCH(F_attp,2*nch,64,&q,&kk,&vv,&pp,&z,&z,&z,&plen,&ch,&sc); LAUNCH(F_attc,16,64,&pp,&pp,&pp,&at,&z,&z,&z,&plen,&ch,&sc);
  if(ATTCHK&&plen<=2048&&(plen<=3||plen%97==0)){ /* the converted kernel runs one thread per head beyond 2048 */ /* Q4E_ATTCHK=1: compare with the converted kernel */
    static CUdeviceptr ref; static float a[4096],b[4096]; if(!ref) ref=dalloc(4096*4); LAUNCH(F_attn,16,64,&q,&kk,&vv,&ref,&H,&KVH,&HD,&plen,&maxpos,&sc);
    CHECK(kuCtxSynchronize()); CHECK(kuMemcpyDtoH(a,at,4096*4)); CHECK(kuMemcpyDtoH(b,ref,4096*4)); double md=0,mr=0; for(int i=0;i<4096;i++){ double d=fabs(a[i]-b[i]); if(d>md)md=d; if(fabs(b[i])>mr)mr=fabs(b[i]); }
    printf("attn check plen %d chunk %d: max|d| %.3e max|ref| %.3e rel %.2e\n",plen,ch,md,mr,md/mr); } }
/* Prefill attention for a batch (step 31): qsa_attn_pf, one workgroup per (kv head, PFA_NT tokens, key chunk); every K/V tile read serves PFA_NT tokens.
   Key chunks only when the batch alone gives fewer than PFA_WG workgroups (short follow-up prompts at long context); then qsa_attn_comb merges
   them (batched form). Q4E_PFA_OLD=1: the per-token decode kernels. Q4E_PFACHK=1: compare every batch with them (qsa_attn_part). */
static void bind(int b);
static CUdeviceptr dATTPB; static int PFA_OLD,PFACHK,PFA_WG=256,PFA_NL=16,PFA_NT=2,PFA_NH=2; enum { PFA_PMAX=1024 };   /* partial buffer: token x chunk pairs */
static double PFA_TKMAX=1.5e9;   /* token x key pairs per dispatch: about 50 ms; a dispatch that runs too long resets the GPU (seen with slow test kernels) */
/* tokens at positions pos0..pos0+B-1 with attention input x[B][E]: update the index caches; returns the mask offset for the attention (0 = dense) */
/* Q4E_QSACHK=1: recompute keys, pools, scores and the top blocks on the host from the same attention input and compare the GPU's mask bits.
 * Independent code path (double sums); caches rounded to f16 like the GPU / llama.cpp.  Only near-ties at the 512th place may differ. */
static int QSA_TOP=512,QSA_CHK; static long QC_TOK,QC_DIFF,QC_SEL; static double QC_GAP;
static int cmp_fdesc(const void*a,const void*b){ float x=*(const float*)a,y=*(const float*)b; return x<y?1:x>y?-1:0; }
static void qsa_check(Layer*y,CUdeviceptr x,int pos0,int B,int L,int sparse){
  static float*raw[NLAY+1],*pk[NLAY+1]; if(!raw[L]){ raw[L]=calloc((size_t)MAXCTX*128,4); pk[L]=calloc((size_t)(MAXCTX/4+1)*128,4); }
  float*xx=malloc((size_t)B*E*4); CHECK(kuMemcpyDtoH(xx,x,(size_t)B*E*4)); uint32_t*mk=0; if(sparse){ mk=malloc(IDX_MASK_BYTES); CHECK(kuMemcpyDtoH(mk,y->kv+(size_t)2*MAXCTX*512*KVB,IDX_MASK_BYTES)); }
  const uint16_t*wk=(const uint16_t*)tdata(tgetf(L,"indexer.k_proj.weight")),*wq=(const uint16_t*)tdata(tgetf(L,"indexer.q_proj.weight")); const float*qg=(const float*)tdata(tgetf(L,"indexer.q_norm.weight")),*kg=(const float*)tdata(tgetf(L,"indexer.k_norm.weight"));
  #define BFV(u) ({ uint32_t u_=(uint32_t)(u)<<16; float f_; memcpy(&f_,&u_,4); f_; })
  for(int b=0;b<B;b++){ int pos=pos0+b; const float*in=xx+(size_t)b*E;
    for(int r=0;r<128;r++){ double a=0; for(int k=0;k<E;k++) a+=(double)BFV(wk[(size_t)r*E+k])*in[k]; raw[L][(size_t)pos*128+r]=(float)(__fp16)(float)a; }
    if(pos%4==3){ int j=pos/4; float v[128]; double ss=0; for(int d=0;d<128;d++){ v[d]=(raw[L][(size_t)(pos-3)*128+d]+raw[L][(size_t)(pos-2)*128+d]+raw[L][(size_t)(pos-1)*128+d]+raw[L][(size_t)pos*128+d])*0.25f; ss+=(double)v[d]*v[d]; }
      float rn=1.0f/sqrtf((float)(ss/128)+EPS); for(int d=0;d<128;d++) v[d]*=rn*kg[d]; const float*rt=RT+(size_t)4*j*64; for(int i=0;i<32;i++){ float a=v[i],c=v[i+32]; v[i]=a*rt[2*i]-c*rt[2*i+1]; v[i+32]=c*rt[2*i]+a*rt[2*i+1]; }
      for(int d=0;d<128;d++) pk[L][(size_t)j*128+d]=(float)(__fp16)v[d]; }
    if(!sparse) continue;
    float q[512]; for(int r=0;r<512;r++){ double a=0; for(int k=0;k<E;k++) a+=(double)BFV(wq[(size_t)r*E+k])*in[k]; q[r]=(float)a; }
    for(int h=0;h<4;h++){ float*v=q+h*128; double ss=0; for(int d=0;d<128;d++) ss+=(double)v[d]*v[d]; float rn=1.0f/sqrtf((float)(ss/128)+EPS); for(int d=0;d<128;d++) v[d]*=rn*qg[d];
      const float*rt=RT+(size_t)pos*64; for(int i=0;i<32;i++){ float a=v[i],c=v[i+32]; v[i]=a*rt[2*i]-c*rt[2*i+1]; v[i+32]=c*rt[2*i]+a*rt[2*i+1]; } }
    int nv=(pos+1)/4; static float sc[8192],so[8192]; for(int j=0;j<nv;j++){ double t=0; for(int h=0;h<4;h++){ double a=0; for(int d=0;d<128;d++) a+=(double)q[h*128+d]*pk[L][(size_t)j*128+d]; if(a>0) t+=a; } sc[j]=(float)(t/sqrt(128.0)); }
    float thr=-1; int need=0; if(nv>QSA_TOP){ memcpy(so,sc,nv*4); qsort(so,nv,4,cmp_fdesc); thr=so[QSA_TOP-1]; need=QSA_TOP; for(int j=0;j<nv;j++) need-=sc[j]>thr; }
    const uint32_t*row=mk+(size_t)(pos&1023)*256; long diff=0,nsel=0;
    for(int j=0;j<=nv&&j<8192;j++){ int want; if(j==nv) want=(pos+1)%4!=0; else if(nv<=QSA_TOP) want=1; else if(sc[j]>thr) want=1; else if(sc[j]==thr){ want=need>0; need-=want; } else want=0;
      int got=row[j>>5]>>(j&31)&1; diff+=want!=got; nsel+=got; if(want!=got){ double g=j<nv&&nv>QSA_TOP?fabs(sc[j]-thr)/(thr>1e-3f?thr:1e-3f):1e9; if(g>QC_GAP) QC_GAP=g; } }
    QC_TOK++; QC_DIFF+=diff; QC_SEL+=nsel; }
  printf("qsachk layer %d pos %d..%d sparse %d: tokens checked %ld, selected pools %ld, mask bits differing %ld, worst relative distance of a differing pool from the cut %.2e\n",L,pos0,pos0+B-1,sparse,QC_TOK,QC_SEL,QC_DIFF,QC_GAP);
  #undef BFV
  free(xx); free(mk); }
static int qsa_select(Layer*y,CUdeviceptr x,int pos0,int B){
  if(QSA_DENSE) return 0;
  int sparse=(pos0+B)/4>QSA_TOP||QSA_TOP>=8192, rows=sparse?640:128, K=E, xs=E, ys=640, z=0, go=512+MAXCTX*64; float eps=EPS; CUdeviceptr w=y->w_idx,xx=x,o=dIDXO,pad=dPAD,pr=y->qparams,raw=y->idx_raw,pk=y->idx_pk,qn=dIDXQ,sc=dIDXS;
  if(B<=4&&!IDXG_OLD) LAUNCH(F_idxgv,rows/4,64,&w,&xx,&o,&pad,&rows,&K,&xs,&ys,&B,&eps);   /* A1: split-K for decode / MTP verify (Q4E_IDXG_OLD=1: old) */
  else if(!IDXG_OLD&&rows%64==0&&K%16==0) LAUNCHB(F_idxgt,rows/64,(B+63)/64,128,&w,&xx,&o,&pad,&rows,&K,&xs,&ys,&B,&eps);   /* step 37: tiled, prefill passes */
  else LAUNCH(F_idxg,(rows/4*((B+3)/4)+63)/64,64,&w,&xx,&o,&pad,&rows,&K,&xs,&ys,&B,&eps);
  LAUNCHB(F_idxp,sparse?5:1,B,64,&o,&pr,&raw,&qn,&pos0,&z,&go,&z,&z,&eps);
  int j0=pos0/4,n=(pos0+B)/4-j0; if(n>0) LAUNCH(F_idxl,n,64,&raw,&pr,&pk,&pad,&j0,&z,&go,&z,&z,&eps);
  if(!sparse){ if(QSA_CHK) qsa_check(y,x,pos0,B,(int)(y-LY),0); return 0; }
  int nvmax=(pos0+B)/4, st=8192, top=QSA_TOP; CUdeviceptr mask=y->kv+(size_t)2*MAXCTX*512*KVB;
  LAUNCHB(F_idxs,(nvmax+63)/64,B,64,&qn,&pk,&sc,&pad,&pos0,&st,&z,&z,&z,&eps);
  LAUNCHB(F_idxsel,1,B,64,&sc,&mask,&pad,&pad,&pos0,&st,&top,&z,&z,&eps);
  if(QSA_CHK) qsa_check(y,x,pos0,B,(int)(y-LY),1);
  return (int)((size_t)2*MAXCTX*512*KVB/4); }
static void pfa_launch(CUfunction f,int nt,CUdeviceptr q,CUdeviceptr at,CUdeviceptr kv,int pos0,int B){   /* B tokens at positions pos0.. : q, out at 4096 floats per token */
  CUdeviceptr kk=kv,vv=kv+(size_t)MAXCTX*512*KVB,pp=dATTPB; float sc=1.0f/16.0f; int nqb=(B+nt-1)/nt,kend=pos0+B,nch=1,ch;
  if(nqb*2<PFA_WG){ nch=(PFA_WG+nqb*2-1)/(nqb*2); if(nch>PFA_PMAX/B) nch=PFA_PMAX/B; if(nch>64) nch=64; if(nch<1) nch=1; }
  ch=(kend+nch-1)/nch; if(ch<64) ch=64; ch=(ch+7)&~7; nch=(kend+ch-1)/ch;
  { void*a[]={&q,&kk,&vv,nch==1?&at:&pp,&pos0,&B,&ch,&nch,&ATT_MASK,&sc}; CHECK(kuLaunchKernel(f,2*nqb,nch,1,nt*8/PFA_NH*PFA_NL,1,1,0,NULL,a,NULL)); }
  if(nch>1){ int str=nch*16*260,os=4096,one=1,plen=pos0+1; LAUNCHB(F_attc,16,B,64,&pp,&pp,&pp,&at,&str,&os,&one,&plen,&ch,&sc); } }
static void attn_b1(CUdeviceptr kv,int pos0,int B,int t0){ pfa_launch(F_attpf,PFA_NT,bQ+(size_t)t0*4096*4,bATT+(size_t)t0*4096*4,kv,pos0,B); }
static void attn_b(CUdeviceptr kv,int pos0,int B,int L){
  int sub=(int)(PFA_TKMAX/(pos0+B)); sub=sub/PFA_NT*PFA_NT; if(sub<PFA_NT) sub=PFA_NT;
  for(int t0=0;t0<B;t0+=sub) attn_b1(kv,pos0+t0,B-t0<sub?B-t0:sub,t0);
  if(PFACHK){
    size_t n=(size_t)B*4096; float*a=malloc(n*4),*r=malloc(n*4); CHECK(kuCtxSynchronize()); CHECK(kuMemcpyDtoH(a,bATT,n*4));
    { int o=DECATT_OLD; DECATT_OLD=1; for(int b=0;b<B;b++){ bind(b); attn(dQ,kv,dATT,pos0+b+1); } DECATT_OLD=o; } CHECK(kuCtxSynchronize()); CHECK(kuMemcpyDtoH(r,bATT,n*4));
    double md=0,mr=0; for(size_t i=0;i<n;i++){ double d=fabs(a[i]-r[i]); if(d>md||d!=d) md=d!=d?1e30:d; if(fabs(r[i])>mr) mr=fabs(r[i]); }
    printf("pfa check layer %d pos0 %d B %d: max|d| %.3e max|ref| %.3e rel %.2e\n",L,pos0,B,md,mr,md/mr);
    CHECK(kuMemcpyHtoD(bATT,a,n*4)); free(a); free(r); } }
static void run_layer(int L,int pos){
  Layer*y=&LY[L]; int z=0,e=E; float sc=1.0f/16.0f;
  hc_mix(&y->hca,0);
  if(y->gdn){ int R1=12288+64,k1=E,k2=4096,ba=12288,zoff=8192; float eps=EPS,l2=1e-6f; CUdeviceptr yy=dY,pad=dPAD,st=y->state,ao=dATT,fin=dFIN,np=y->gnorm,cs=y->conv_state,pr=y->gparams;
    int co=y->cur*(int)CV_N, so=y->cur*(int)(ST_N/4);
    dgemv(y,y->w_qkvzba,dMIX,dY,R1,k1); LAUNCH(F_gdn_pre,65,64,&yy,&pr,&cs,&pad,&ba,&co,&co,&z,&z,&l2); LAUNCH(F_gdn_delta,GDN_DELTA_WG,64,&yy,&st,&ao,&yy,&ba,&so,&so,&z,&z,&eps);
    LAUNCH(F_gdn_post,32,64,&ao,&yy,&np,&fin,&zoff,&z,&z,&z,&z,&eps); dgemv(y,y->w_out,fin,dBO,E,k2); }
  else { int R1=9216,k1=E,k2=4096,voff=MAXCTX*512,H=16,KVH=2,HD=256,maxpos=MAXCTX,plen=pos+1,p=pos; float eps=EPS; CUdeviceptr yy=dY,pr=y->qparams,q=dQ,kv=y->kv,kk=y->kv,vv=y->kv+(size_t)MAXCTX*512*KVB,at=dATT,ga=dGATE,pad=dPAD;
    dgemv(y,y->w_qkv,dMIX,dY,R1,k1); LAUNCH(F_qsa_prep,20,64,&yy,&pr,&q,&kv,&p,&voff,&z,&z,&z,&eps); ATT_MASK=qsa_select(y,dMIX,p,1); attn(q,kv,at,plen); ATT_MASK=0;
    LAUNCH(F_qsa_gate,64,64,&at,&yy,&ga,&pad,&z,&z,&z,&z,&z,&eps); dgemv(y,y->w_o,dGATE,dBO,E,k2); }
  hc_combine(dBO); check_resid(L);
  hc_mix(&y->hcf,0); ffn_block(y,L); hc_combine(dFFN); (void)e; }

static void bind(int b){ dX=bX+(size_t)b*HC*E*4; dXN=bXN+(size_t)b*HC*E*4; dLI=bLI+(size_t)b*512*4; dMIX=bMIX+(size_t)b*E*4; dY=bY+(size_t)b*12400*4; dBO=bBO+(size_t)b*E*4; dQ=bQ+(size_t)b*4096*4; dATT=bATT+(size_t)b*4096*4; dGATE=bGATE+(size_t)b*4096*4; dFIN=bFIN+(size_t)b*4096*4;
  dLG=bLG+(size_t)b*272*4; dID=bID+(size_t)b*64; dW=bW+(size_t)b*64; dGU8=bGU8+(size_t)b*2*NUSED*FFE*4; dSGU=bSGU+(size_t)b*2*FFE*4; dHH=bHH+(size_t)b*9*FFE*4; dY9=bY9+(size_t)b*9*E*4; dFFN=bFFN+(size_t)b*E*4; }
/* int8-dot GEMM over B tokens: quantize the activations (q8_quant), then q8_0p_gemm_i8 in groups of GNT tokens */
static int GNT=8;   /* tokens per workgroup of q8_0p_gemm_i8 (NT of Q8DCFG; env Q4E_GNT) */
static int GTH=64, GRPW=32;          /* rows per workgroup of the generated kernel: R * TH / 16 (config "8 8 64 2", step 29; env Q4E_GRPW) */
static void quant_bx(CUdeviceptr x,int ldx,int K,int nvec,int silu_flag,float mul,CUdeviceptr xq){ CUdeviceptr pad=dPAD; int nt=nvec,kk=K,l=ldx,qs=K/256*88; void*a[]={&x,&xq,&pad,&pad,&kk,&nt,&l,&qs,&silu_flag,&mul}; CHECK(kuLaunchKernel(F_quant,(nvec*(K/32)+63)/64,1,1,64,1,1,0,NULL,a,NULL)); }
static void quant_b(CUdeviceptr x,int ldx,int K,int B,int silu_flag,float mul){ quant_bx(x,ldx,K,B,silu_flag,mul,dXQ); }
static void gemm_bxf(CUfunction F_gemm,CUdeviceptr w,CUdeviceptr xq0,int qs,CUdeviceptr y,int ldy,int rows,int K,int B){ float zf=0; CUdeviceptr pad=dPAD;
  if(K==256&&!PERTOK&&!NOK1){ int r=rows,k=K,l=ldy,nb=B; CUdeviceptr xq=xq0,yy=y; void*a[]={&w,&xq,&yy,&pad,&r,&k,&nb,&qs,&l,&zf}; CHECK(kuLaunchKernel(F_gemm1,(B+7)/8,(rows+31)/32,1,64,1,1,0,NULL,a,NULL)); return; }   /* config "2 2 16 4": 32 rows x 8 tokens */
  if(PERTOK){ for(int g=0;g<B;g+=GNT){ int nb=B-g<GNT?B-g:GNT; CUdeviceptr xq=xq0+(size_t)g*qs*4, yy=y+(size_t)g*ldy*4; int r=rows,k=K,l=ldy; void*a[]={&w,&xq,&yy,&pad,&r,&k,&nb,&qs,&l,&zf}; CHECK(kuLaunchKernel(F_gemm,(rows+GRPW-1)/GRPW,1,1,64,1,1,0,NULL,a,NULL)); } return; }
  { int nb=B,r=rows,k=K,l=ldy,nrb=(rows+GRPW-1)/GRPW,ntg=(B+GNT-1)/GNT; float swp=GEMM_SWAP?1.0f:0.0f; CUdeviceptr xq=xq0,yy=y; void*a[]={&w,&xq,&yy,&pad,&r,&k,&nb,&qs,&l,&swp};
    if(GEMM_SWAP) CHECK(kuLaunchKernel(F_gemm,ntg,nrb,1,GTH,1,1,0,NULL,a,NULL)); else CHECK(kuLaunchKernel(F_gemm,nrb,ntg,1,GTH,1,1,0,NULL,a,NULL)); } }   /* all token groups in one dispatch (grid y) */
static void gemm_bx(CUdeviceptr w,CUdeviceptr xq0,int qs,CUdeviceptr y,int ldy,int rows,int K,int B){ gemm_bxf(F_gemm,w,xq0,qs,y,ldy,rows,K,B); }
static void gemm_b(CUdeviceptr w,CUdeviceptr y,int ldy,int rows,int K,int B){ gemm_bx(w,dXQ,K/256*88,y,ldy,rows,K,B); }
/* step C: dense projections of a layer, Q8_0 or q6_0p (y->q6) */
static CUfunction F_q6,F_q6v2,F_q6gemm;
static void dgemv(const Layer*y,CUdeviceptr w,CUdeviceptr x,CUdeviceptr o,int rows,int K){ if(y->q6) LAUNCH(F_q6,(rows+31)/32,128,&w,&x,&o,&rows,&K); else gemv_q8(w,x,o,rows,K); }
static void dgemm(const Layer*y,CUdeviceptr w,CUdeviceptr o,int ldy,int rows,int K,int B){ if(y->q6) gemm_bxf(F_q6gemm,w,dXQ,K/256*88,o,ldy,rows,K,B); else gemm_b(w,o,ldy,rows,K,B); }
/* step N2 (moe/PLAN.md): dense prefill matmuls on the Hexagon NPU, y[B][rows] = x[B][K] . W^T from the GPU's own q8_0p weights (dma-bufs mapped into the DSP,
 * no copy), fp16 activations on HMX.  Build: NPU=1 scripts/build-q4e.sh -> build-llm-vk/q4e-npu; run with Q4E_NPU=1 and ADSP_LIBRARY_PATH=build-npu/dsp.
 * npu_dgemm returns 0 when the NPU is off (the caller runs the GPU path). */
static int NPU_ON,NPU_NTH=4,NPU_MINB=64,NPU_MINK=1024,NPU_CHK,NPU_STALE,NPU_MASK=-1;   /* Q4E_NPU_MINB: smaller batches stay on the GPU (sync + call overhead) */
 static long NPU_CALLS; static double NPU_WALL,NPU_DSP;
#ifdef Q4E_WITH_NPU
#include "npu.h"
int q8b_vk_export(CUdeviceptr p,int*fd,void**host,size_t*off,size_t*size);
static struct { int fd; uint32_t va; int fresh; } NPUM[2048]; static int NNPUM;
static uint32_t npu_va(CUdeviceptr p,int*fresh){ int fd; void*host; size_t off,size; if(q8b_vk_export(p,&fd,&host,&off,&size)) return 0;
  for(int i=0;i<NNPUM;i++) if(NPUM[i].fd==fd){ *fresh=NPUM[i].fresh; NPUM[i].fresh=0; return NPUM[i].va+(uint32_t)off; }
  if(NNPUM>=2048) return 0; uint32_t va; double hm,dm; if(npu_map(fd,host,size,&va,&hm,&dm)) return 0;
  NPUM[NNPUM].fd=fd; NPUM[NNPUM].va=va; NPUM[NNPUM].fresh=0; NNPUM++; *fresh=1; return va+(uint32_t)off; }
static int npu_dgemm6(CUdeviceptr w,CUdeviceptr x,int ldx,int K,CUdeviceptr y,int ldy,int rows,int B,int q6){
  if(q6&&!getenv("Q4E_NPU_Q6")) return 0;   /* step C: the DSP has no q6_0p dequantizer yet -> those matmuls stay on the GPU */
  if(!NPU_ON||B<NPU_MINB||K<NPU_MINK) return 0;
  { int cls=rows==12352?1:rows==9216?4:K==4096?2:rows==1024?16:32; if(!(NPU_MASK&cls)) return 0; }   /* Q4E_NPU_MASK: 1 GDN in, 2 out-projections, 4 QSA qkv, 16 shared gate/up */   /* K = 512 (shared expert down, 2048 x 512): 2.6 ms on the NPU, ~1.4 on the GPU */
  int fw=0,fx=0,fy=0; uint32_t wv=npu_va(w,&fw),xv=npu_va(x,&fx),yv=npu_va(y,&fy);
  if(!wv||!xv||!yv){ fprintf(stderr,"npu: cannot map (w %u x %u y %u), NPU off from here\n",wv,xv,yv); NPU_ON=0; return 0; }
  double t0=now(); CHECK(kuCtxSynchronize());   /* the GPU has written x */
  uint64 tt,ta,td,th,to; int e=q8bnpu_mm_q8p(npu_handle(),wv,(uint32_t)rows,(uint32_t)K,xv,(uint32_t)ldx,(uint32_t)B,yv,(uint32_t)ldy,(uint32_t)NPU_NTH,3u|(fw?4u:0u)|(q6?0x40u:0u),&tt,&ta,&td,&th,&to);
  if(e){ fprintf(stderr,"npu: mm %d x %d x %d failed 0x%x, NPU off from here\n",rows,K,B,e); NPU_ON=0; return 0; }
  NPU_CALLS++; NPU_WALL+=now()-t0; NPU_DSP+=tt*1e-6;
  if(NPU_STALE&&!q6){   /* Q4E_NPU_STALE=1: does the GPU read what the DSP wrote?  q8-quantize y on the GPU right away, and again from a copy the CPU made
                    * into a buffer the GPU has never touched; the two results must be bit-identical */
    static CUdeviceptr sc,q1,q2; if(!sc){ sc=dalloc((size_t)BMAX*12400*4); q1=dalloc((size_t)BMAX*(12288/256*88)*4+256); q2=dalloc((size_t)BMAX*(12288/256*88)*4+256); }
    int Kq=rows-rows%256; size_t nb=((size_t)(B-1)*ldy+rows)*4, nq=(size_t)B*(Kq/256*88)*4;
    quant_bx(y,ldy,Kq,B,0,0.0f,q1); CHECK(kuCtxSynchronize()); CHECK(kuMemcpyDtoD(sc,y,nb)); quant_bx(sc,ldy,Kq,B,0,0.0f,q2); CHECK(kuCtxSynchronize());
    uint32_t*h1=malloc(nq),*h2=malloc(nq); CHECK(kuMemcpyDtoH(h1,q1,nq)); CHECK(kuMemcpyDtoH(h2,q2,nq)); long nd=0,first=-1; for(size_t i=0;i<nq/4;i++) if(h1[i]!=h2[i]){ nd++; if(first<0) first=(long)i; }
    static long calls,bad; calls++; bad+=nd!=0; printf("npustale %d x %d x %d: %ld of %zu quant words differ (first %ld)%s; calls %ld, with stale reads %ld\n",rows,K,B,nd,nq/4,first,nd?" STALE":"",calls,bad); free(h1); free(h2); }
  if(NPU_CHK&&!q6){   /* Q4E_NPU_CHK=1: the GPU int8 path into a scratch buffer, NMSE of each against the other and of both vs fp64 on 64 sampled outputs */
    static CUdeviceptr yc; if(!yc) yc=dalloc((size_t)BMAX*9*E*4);   /* largest ldy: 9*E (shared expert down) */
    quant_b(x,ldx,K,B,0,0.0f); gemm_b(w,yc,ldy,rows,K,B); CHECK(kuCtxSynchronize());
    size_t nb=((size_t)(B-1)*ldy+rows)*4; float*a=malloc(nb),*g=malloc(nb); CHECK(kuMemcpyDtoH(a,y,nb)); CHECK(kuMemcpyDtoH(g,yc,nb));   /* y may be a column slice */
    double d=0,r=0; for(int b=0;b<B;b++) for(int i=0;i<rows;i++){ double u=a[(size_t)b*ldy+i],v=g[(size_t)b*ldy+i]; d+=(u-v)*(u-v); r+=v*v; }
    /* fp64 reference on 32 sampled rows x all tokens: W rows dequantized from q8_0p (unit = 8 fp16 scales + 8 x 32 int8), x as stored (fp32) */
    size_t wrow=(size_t)K/256*272,nx=((size_t)(B-1)*ldx+K)*4; uint8_t*wr=malloc(wrow); float*xx=malloc(nx); double*wd=malloc((size_t)K*8); CHECK(kuMemcpyDtoH(xx,x,nx));
    double en=0,eg=0,rr=0,wn=0,wg=0,ban=0,bag=0,bn=0,bg=0; long nzw=0,sub=0; int wnr=-1,wgr=-1,nsr=rows==12352?96:32;   /* GDN in-projection: also all 64 beta/alpha rows (12288..12351) */
    for(int si=0;si<nsr;si++){ int row=si<32?(int)((long)si*rows/32+si%7):12288+si-32; if(row>=rows) row=rows-1; CHECK(kuMemcpyDtoH(wr,w+(size_t)row*wrow,wrow)); double rn=0,rg=0,rt=0;
      for(int u=0;u<K/256;u++) for(int bb=0;bb<8;bb++){ __fp16 dh; memcpy(&dh,wr+(size_t)u*272+2*bb,2); for(int j=0;j<32;j++) wd[u*256+bb*32+j]=(double)dh*(int8_t)wr[(size_t)u*272+16+bb*32+j]; }
      for(int b=0;b<B;b++){ double t=0; const float*xr=xx+(size_t)b*ldx; for(int k=0;k<K;k++) t+=wd[k]*xr[k];
        double un=a[(size_t)b*ldy+row]-t,ug=g[(size_t)b*ldy+row]-t; en+=un*un; eg+=ug*ug; rr+=t*t; bn+=un*t; bg+=ug*t; rn+=un*un; rg+=ug*ug; rt+=t*t; }
      if(rt>0){ if(rn/rt>wn){ wn=rn/rt; wnr=row; } if(rg/rt>wg){ wg=rg/rt; wgr=row; } if(row>=12288&&rows==12352){ if(rn/rt>ban) ban=rn/rt; if(rg/rt>bag) bag=rg/rt; } }
      if(row>=12288&&rows==12352) for(int k=0;k<K;k++) if(wd[k]!=0){ nzw++; sub+=fabs(wd[k])<6.1e-5; } }
    printf("npuchk %d x %d x %d: NMSE npu vs gpu %.3e, vs fp64: npu %.3e gpu %.3e, |y|rms %.3e, npu %.2f ms; worst row: npu %.2e (row %d) gpu %.2e (row %d); beta/alpha rows: worst npu %.2e gpu %.2e, weights below fp16 normal %.1f %%; relative bias npu %+.2e gpu %+.2e\n",rows,K,B,d/(r>0?r:1),en/(rr>0?rr:1),eg/(rr>0?rr:1),sqrt(r/((double)B*rows)),tt*1e-3,wn,wnr,wg,wgr,ban,bag,nzw?100.0*sub/nzw:0.0,bn/(rr>0?rr:1),bg/(rr>0?rr:1));
    free(a); free(g); free(wr); free(xx); free(wd); }
  return 1; }
static void npu_report(void){ if(NPU_CALLS) printf("npu: %ld matmuls, wall %.2f s (incl. GPU sync), DSP %.2f s, %d maps\n",NPU_CALLS,NPU_WALL,NPU_DSP,NNPUM); }
/* default on since 2026-12-09 (user decision on the paired KLD evidence, RESULTS.md "NPU step N2: paired full-model check"); Q4E_NPU=0 = GPU only */
static int npu_wanted(void){ const char*e=getenv("Q4E_NPU"); return !e||strcmp(e,"0")!=0; }
static void npu_start(void){ if(!npu_wanted()) return;
  if(!getenv("ADSP_LIBRARY_PATH")){ char ex[512]; ssize_t n=readlink("/proc/self/exe",ex,sizeof ex-40); if(n>0){ ex[n]=0; char*sl=strrchr(ex,'/'); if(sl){ strcpy(sl,"/../build-npu/dsp"); setenv("ADSP_LIBRARY_PATH",ex,1); } } }   /* libq8bnpu_skel.so next to the build */ if(getenv("Q4E_NPU_THREADS")) NPU_NTH=atoi(getenv("Q4E_NPU_THREADS")); if(getenv("Q4E_NPU_MINB")) NPU_MINB=atoi(getenv("Q4E_NPU_MINB")); NPU_CHK=getenv("Q4E_NPU_CHK")!=0; NPU_STALE=getenv("Q4E_NPU_STALE")!=0; if(getenv("Q4E_NPU_MASK")) NPU_MASK=atoi(getenv("Q4E_NPU_MASK")); if(getenv("Q4E_NPU_MINK")) NPU_MINK=atoi(getenv("Q4E_NPU_MINK"));
  if(npu_open(1)){ fprintf(stderr,"npu: open failed (ADSP_LIBRARY_PATH %s), running on the GPU only\n",getenv("ADSP_LIBRARY_PATH")); return; } NPU_ON=1; atexit(npu_report); printf("npu: on, %d HVX threads\n",NPU_NTH); }
#else
static int npu_dgemm6(CUdeviceptr w,CUdeviceptr x,int ldx,int K,CUdeviceptr y,int ldy,int rows,int B,int q6){ (void)w;(void)x;(void)ldx;(void)K;(void)y;(void)ldy;(void)rows;(void)B;(void)q6; return 0; }
static int npu_wanted(void){ return 0; }
static void npu_start(void){ const char*e=getenv("Q4E_NPU"); if(e&&strcmp(e,"0")) fprintf(stderr,"Q4E_NPU: this binary is built without the NPU (NPU=0 scripts/build-q4e.sh)\n"); }
#endif
static int npu_dgemm(CUdeviceptr w,CUdeviceptr x,int ldx,int K,CUdeviceptr y,int ldy,int rows,int B){ return npu_dgemm6(w,x,ldx,K,y,ldy,rows,B,0); }
static void hc_combine_b(CUdeviceptr blk,int B){ int e=E,off=256,hc=HC,ls=512,z=0; float sc=1.0f/HC; CUdeviceptr x=bX,li=bLI,pad=dPAD; (void)pad; LAUNCHB(F_combine,(HC*E/4+63)/64,B,64,&x,&blk,&li,&x,&e,&off,&hc,&ls,&z,&sc); }
static void hc_mix_b(const HCW*h,int B){
  int e=E,hc=HC,z=0; float sc=1.0f/HC; CUdeviceptr pad=dPAD;
  if(PERTOK){ for(int b=0;b<B;b++){ bind(b); CUdeviceptr x=dX,xn=dXN; LAUNCH(F_norm,HC,64,&x,&h->norm,&xn,&pad,&e,&hc,&z,&z,&z,&EPS); } }
  else { CUdeviceptr x=bX,xn=bXN; int ts=HC*E; LAUNCHB(F_norm,HC,B,64,&x,&h->norm,&xn,&pad,&e,&ts,&z,&z,&z,&EPS); }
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
  CUdeviceptr gu=y->gu,dn=y->dn; size_t eb1=y->eb1,eb2=y->eb2; int es1=(int)(eb1/16),es2=y->tdn==14?(int)(E*(FFE/256)):(int)(eb2/16),mstride=y->gms;
  /* expert-grouped int8 GEMMs exist for Q4_K / Q5_K gate+up, Q5_K / Q6_K down and the IQ types (q4x, gen_iq_moe_g.py); other halves run per token */
  int ggu=!NOGROUP&&(y->tgu==12||y->tgu==13||(iq_is(y->tgu)&&F_iqg[y->tgu])), gdn=!NOGROUP&&(y->tdn==13||y->tdn==14||(y->tdn==12&&F_mdn4)||(iq_is(y->tdn)&&F_iqg[y->tdn]));
  for(int g=0;g<B;g+=16){ int nb=B-g<16?B-g:16,ldx=E,ldo=272; CUdeviceptr x=bMIX+(size_t)g*E*4,o=bLG+(size_t)g*272*4; float zf=0; void*a[]={&y->router,&x,&o,&dPAD,&N,&K,&nb,&ldx,&ldo,&zf}; CHECK(kuLaunchKernel(F_router_b,257,1,1,64,1,1,0,NULL,a,NULL)); }
  if(PERTOK){ for(int b=0;b<B;b++){ bind(b); LAUNCH(F_topk,1,64,&dLG,&dID,&dW,&dPAD,&ne,&nuse,&nrm,&z,&z,&sc1); } }
  else { int ls=272,is=16; LAUNCHB(F_topk,1,B,64,&bLG,&bID,&bW,&dPAD,&ne,&nuse,&nrm,&ls,&is,&sc1); }
  quant_b(bMIX,E,E,B,0,0.0f); if(!npu_dgemm(y->w_gu_sh,bMIX,E,E,bSGU,2*FFE,2*FFE,B)) gemm_b(y->w_gu_sh,bSGU,2*FFE,2*FFE,E,B);   /* dXQ stays: the expert GEMMs read it */
  if(y->tgu==8){   /* MTP block (Q8_0 experts, no grouped kernel): routed experts per token with the decode kernel, the rest batched */
    int es2q=(int)(eb2/16);
    for(int b=0;b<B;b++){ bind(b); CUdeviceptr x=dMIX; LAUNCH(F_q8moe,(NUSED*2*FFE+15)/16,128,&gu,&dID,&x,&dGU8,&rpe1,&K1,&es1,&xs0,&ns,&mstride); }
    { int s1=2*NUSED*FFE,s2=16,s3=2*FFE,s4=9*FFE; LAUNCHB(F_act,72,B,64,&bGU8,&bW,&bSGU,&bHH,&s1,&s2,&s3,&s4,&z,&sc1); }
    for(int b=0;b<B;b++){ bind(b); LAUNCH(F_q8moe,(NUSED*E+15)/16,128,&dn,&dID,&dHH,&dY9,&rpe2,&K2,&es2q,&xs1,&ns,&z); }
    quant_b(bHH+(size_t)NUSED*FFE*4,9*FFE,FFE,B,0,0.0f); gemm_b(y->w_dn_sh,bY9+(size_t)NUSED*E*4,9*E,E,FFE,B);
  } else {
    if(ggu||gdn){ int nb=B,ldi=16,bm=BMAX; float zf=0; CUdeviceptr ids=bID,lst=bLST,pad=dPAD; void*a[]={&ids,&lst,&pad,&pad,&nb,&ldi,&bm,&z,&z,&zf}; CHECK(kuLaunchKernel(F_bucket,1,1,1,256,1,1,0,NULL,a,NULL)); }
    if(ggu){ CUfunction f=iq_is(y->tgu)?F_iqg[y->tgu]:y->tgu==12?F_mgu4:F_mgu5; int p4=FFE,p5=E,p6=es1,p7=E/256*88,p8=BMAX,p9=mstride; CUdeviceptr lst=bLST,xq=dXQ,out=bGU8; void*a[]={&gu,&lst,&xq,&out,&p4,&p5,&p6,&p7,&p8,&p9}; if(iq_is(y->tgu)) CHECK(kuLaunchKernel(f,2*FFE/iqg_rpw(y->tgu),256,1,IQG_TH,1,1,0,NULL,a,NULL)); else CHECK(kuLaunchKernel(f,2*FFE/16,256,1,64,1,1,0,NULL,a,NULL)); }
    else for(int b=0;b<B;b++){ bind(b); exp_launch(y,0,gu,dID,dMIX,dGU8,rpe1,K1,es1,xs0,ns,mstride); }
    if(PERTOK){ for(int b=0;b<B;b++){ bind(b); LAUNCH(F_act,72,64,&dGU8,&dW,&dSGU,&dHH,&z,&z,&z,&z,&z,&sc1); } }
    else { int s1=2*NUSED*FFE,s2=16,s3=2*FFE,s4=9*FFE; LAUNCHB(F_act,72,B,64,&bGU8,&bW,&bSGU,&bHH,&s1,&s2,&s3,&s4,&z,&sc1); }
    if(gdn){
      quant_bx(bHH,FFE,FFE,B*9,0,0.0f,dXQ2);
      { CUfunction f=iq_is(y->tdn)?F_iqg[y->tdn]:y->tdn==12?F_mdn4:y->tdn==13?F_mdn5:F_mdn6; int p4=E,p5=FFE,p6=es2,p7=FFE/256*88,p8=BMAX,p9=0; CUdeviceptr lst=bLST,xq=dXQ2,out=bY9; void*a[]={&dn,&lst,&xq,&out,&p4,&p5,&p6,&p7,&p8,&p9}; if(iq_is(y->tdn)) CHECK(kuLaunchKernel(f,E/iqg_rpw(y->tdn),256,1,IQG_TH,1,1,0,NULL,a,NULL)); else CHECK(kuLaunchKernel(f,E/16,256,1,64,1,1,0,NULL,a,NULL)); }
      if(!npu_dgemm(y->w_dn_sh,bHH+(size_t)NUSED*FFE*4,9*FFE,FFE,bY9+(size_t)NUSED*E*4,9*E,E,B)) gemm_bx(y->w_dn_sh,dXQ2+(size_t)8*176*4,9*176,bY9+(size_t)NUSED*E*4,9*E,E,FFE,B);
    } else {
      for(int b=0;b<B;b++){ bind(b); exp_launch(y,1,dn,dID,dHH,dY9,rpe2,K2,es2,xs1,ns,0); }
      quant_b(bHH+(size_t)NUSED*FFE*4,9*FFE,FFE,B,0,0.0f); gemm_b(y->w_dn_sh,bY9+(size_t)NUSED*E*4,9*E,E,FFE,B); }
  }
  if(PERTOK){ for(int b=0;b<B;b++){ bind(b); LAUNCH(F_comb,32,64,&dY9,&dLG,&dFFN,&dPAD,&shoff,&z,&z,&z,&z,&sc1); } }
  else { int s1=9*E,s2=272,s3=E; LAUNCHB(F_comb,32,B,64,&bY9,&bLG,&bFFN,&dPAD,&shoff,&s1,&s2,&s3,&z,&sc1); } (void)L; }
static void run_layer_b(int L,int pos0,int B,int t0){
  Layer*y=&LY[L]; int z=0; float sc=1.0f/16.0f;
  hc_mix_b(&y->hca,B);
  if(y->gdn){ int ba=12288,zoff=8192; float eps=EPS,l2=1e-6f;
    if(!(y->w8a?npu_dgemm(y->w8a,bMIX,E,E,bY,12400,12352,B):npu_dgemm6(y->w_qkvzba,bMIX,E,E,bY,12400,12352,B,y->q6))){ quant_b(bMIX,E,E,B,0,0.0f); dgemm(y,y->w_qkvzba,bY,12400,12352,E,B); }
    { CUdeviceptr yy=bY,pr=y->gparams,cs=y->conv_state+(size_t)y->cur*CV_N*4,pad=dPAD,st=y->state+(size_t)y->cur*ST_N*4,ao=bATT; int nb=B,ys=12400,os=4096; void*a1[]={&yy,&pr,&cs,&pad,&ba,&nb,&ys,&z,&z,&l2}; CHECK(kuLaunchKernel(F_gdn_pre_b,65,1,1,64,1,1,0,NULL,a1,NULL));
      void*a2[]={&yy,&st,&ao,&yy,&ba,&nb,&ys,&os,&z,&eps}; CHECK(kuLaunchKernel(F_gdn_delta_b,512,1,1,64,1,1,0,NULL,a2,NULL)); }
    if(PERTOK){ for(int b=0;b<B;b++){ bind(b); CUdeviceptr yy=dY,ao=dATT,fin=dFIN,np=y->gnorm; LAUNCH(F_gdn_post,32,64,&ao,&yy,&np,&fin,&zoff,&z,&z,&z,&z,&eps); } }
    else { int s1=4096,s2=12400; CUdeviceptr np=y->gnorm; LAUNCHB(F_gdn_post,32,B,64,&bATT,&bY,&np,&bFIN,&zoff,&s1,&s2,&z,&z,&eps); }
    if(!(y->w8b?npu_dgemm(y->w8b,bFIN,4096,4096,bBO,E,E,B):npu_dgemm6(y->w_out,bFIN,4096,4096,bBO,E,E,B,y->q6))){ quant_b(bFIN,4096,4096,B,0,0.0f); dgemm(y,y->w_out,bBO,E,E,4096,B); } }
  else { int voff=MAXCTX*512,H=16,KVH=2,HD=256,maxpos=MAXCTX; float eps=EPS;
    if(!(y->w8a?npu_dgemm(y->w8a,bMIX,E,E,bY,12400,9216,B):npu_dgemm6(y->w_qkv,bMIX,E,E,bY,12400,9216,B,y->q6))){ quant_b(bMIX,E,E,B,0,0.0f); dgemm(y,y->w_qkv,bY,12400,9216,E,B); }
    if(PFA_OLD||PERTOK){ for(int b=0;b<B;b++){ bind(b); int p=pos0+b,plen=p+1; CUdeviceptr yy=dY,pr=y->qparams,q=dQ,kv=y->kv,kk=y->kv,vv=y->kv+(size_t)MAXCTX*512*KVB,at=dATT,ga=dGATE,pad=dPAD;
      LAUNCH(F_qsa_prep,20,64,&yy,&pr,&q,&kv,&p,&voff,&z,&z,&z,&eps); ATT_MASK=qsa_select(y,dMIX,p,1); attn(q,kv,at,plen); ATT_MASK=0; LAUNCH(F_qsa_gate,64,64,&at,&yy,&ga,&pad,&z,&z,&z,&z,&z,&eps); } }
    else { int p=pos0,s6=12400,s7=4096; CUdeviceptr yy=bY,pr=y->qparams,q=bQ,kv=y->kv,at=bATT,ga=bGATE,pad=dPAD;   /* step 31: prep and gate for the whole batch, tiled attention */
      LAUNCHB(F_qsa_prep,20,B,64,&yy,&pr,&q,&kv,&p,&voff,&s6,&s7,&z,&eps); ATT_MASK=qsa_select(y,bMIX,pos0,B); attn_b(kv,pos0,B,L); ATT_MASK=0; LAUNCHB(F_qsa_gate,64,B,64,&at,&yy,&ga,&pad,&s7,&s6,&z,&z,&z,&eps); }
    if(!(y->w8b?npu_dgemm(y->w8b,bGATE,4096,4096,bBO,E,E,B):npu_dgemm6(y->w_o,bGATE,4096,4096,bBO,E,E,B,y->q6))){ quant_b(bGATE,4096,4096,B,0,0.0f); dgemm(y,y->w_o,bBO,E,E,4096,B); } }
  if(PERTOK||CHECKDIR){ for(int b=0;b<B;b++){ bind(b); hc_combine(dBO); if(CHECKDIR){ CUR_T=t0+b; check_resid(L); } } } else hc_combine_b(bBO,B);
  hc_mix_b(&y->hcf,B); ffn_block_b(y,L,B);
  if(PERTOK){ for(int b=0;b<B;b++){ bind(b); hc_combine(dFFN); } } else hc_combine_b(bFFN,B); }
static int TOKS[CTX_LIMIT+16];
/* ---------------- quality: KL divergence vs llama.cpp (llama-perplexity --kl-divergence-base file) ----------------
 * Same statistics as llama.cpp's --kl-divergence: per position p >= n_ctx/2 the base log-probs (uint16-compressed) are compared with ours. */
static int KLD_ON, KLD_FIRST, KLD_LAST; static const uint16_t *KLD_BASE; static int KLD_NV; static uint16_t*KLD_SAVEBUF;  /* rows for positions FIRST..LAST of the current chunk */
static double K_nll,K_nllb,K_kld,K_pd2,K_maxpd; static long K_n,K_same; static double K_kldmax; static int K_kldmax_pos;
static double K_bk[4]; static long K_bn[4],K_bs[4];   /* quarters of the scored position range */
static int KP_CUR=-1; static double*KPV[4]; static char*KPS[4]; static long KPN[4];   /* per-position KLD and same-top-1 of each pass (Q4E_KLD_PAIR) */
static void kld_eval(const float*lg,int pos){
  const uint16_t*bp=KLD_BASE+(size_t)(pos-KLD_FIRST)*KLD_NV; int tok=TOKS[pos+1]; const int NVOC=248320;
  float mx=lg[0]; int im=0; for(int i=1;i<NVOC;i++) if(lg[i]>mx){ mx=lg[i]; im=i; }
  double se=0; for(int i=0;i<NVOC;i++) se+=exp((double)lg[i]-mx); double lse=mx+log(se);
  float sc,mn; memcpy(&sc,bp,4); memcpy(&mn,bp+2,4); bp+=4;
  double nll=lse-lg[tok], nllb=-(sc*bp[tok]+mn); double sum=0; int ib=0; float pbm=0;
  for(int i=0;i<NVOC;i++){ float pl=sc*bp[i]+mn; if(i==0||pl>pbm){ pbm=pl; ib=i; } if(pl>-16.f){ double pb=exp(pl); sum+=pb*(pl-(lg[i]-lse)); } }
  K_nll+=nll; K_nllb+=nllb; K_kld+=sum; K_n++; K_same+=(im==ib); { int q=(pos-KLD_FIRST)*4/(KLD_LAST-KLD_FIRST+1); K_bk[q]+=sum; K_bn[q]++; K_bs[q]+=(im==ib); } if(sum>K_kldmax){ K_kldmax=sum; K_kldmax_pos=pos; }
  double pd=exp(-nll)-exp(-nllb); K_pd2+=pd*pd; if(fabs(pd)>K_maxpd) K_maxpd=fabs(pd);
  if(KP_CUR>=0&&K_n<=(1<<16)){ if(!KPV[KP_CUR]){ KPV[KP_CUR]=malloc((size_t)8<<16); KPS[KP_CUR]=malloc((size_t)1<<16); } KPV[KP_CUR][K_n-1]=sum; KPS[KP_CUR][K_n-1]=im==ib; KPN[KP_CUR]=K_n; }
  if(KLD_SAVEBUF){   /* Q4E_KLD_SAVE: our own log-probs in the base-file row format (floor -20, 16-bit steps of 20/65535 at most) */
    uint16_t*o=KLD_SAVEBUF+(size_t)(pos-KLD_FIRST)*KLD_NV; float lmn=-20.f,lmx=(float)(mx-lse),scl=(lmx-lmn)/65535.f; memcpy(o,&scl,4); memcpy(o+2,&lmn,4);
    for(int i=0;i<NVOC;i++){ double l=lg[i]-lse; if(l<lmn) l=lmn; o[4+i]=(uint16_t)lrint((l-lmn)/scl); } } }
/* Q4E_KLD_PAIR: paired comparison of the NPU prefill pass (0) and the GPU-only prefill pass (3) on the same positions: mean KLD of each with its
 * standard error, the paired difference with a bootstrap 95 % interval, top-1 flips, and how much of the difference the 10 largest positions carry */
static int cmpd(const void*a,const void*b);
static int cmp_dabs(const void*a,const void*b){ double x=fabs(*(const double*)a),y=fabs(*(const double*)b); return x<y?1:x>y?-1:0; }
static void kld_pair_report(const char*file){
  long n=KPN[0]<KPN[3]?KPN[0]:KPN[3]; if(n<2) return; double sa=0,sb=0,qa=0,qb=0,sd=0,qd=0; long ta=0,tb=0,oa=0,ob=0; double*d=malloc(n*8);
  for(long i=0;i<n;i++){ double a=KPV[0][i],b=KPV[3][i]; sa+=a; sb+=b; qa+=a*a; qb+=b*b; d[i]=a-b; sd+=d[i]; qd+=d[i]*d[i]; ta+=KPS[0][i]; tb+=KPS[3][i]; oa+=KPS[0][i]&&!KPS[3][i]; ob+=KPS[3][i]&&!KPS[0][i]; }
  double ma=sa/n,mb=sb/n,md=sd/n, sea=sqrt((qa/n-ma*ma)/(n-1)), seb=sqrt((qb/n-mb*mb)/(n-1)), sed=sqrt((qd/n-md*md)/(n-1));
  double*bs=malloc(2000*8); uint64_t r=0x9e3779b97f4a7c15ull; for(int k=0;k<2000;k++){ double t=0; for(long i=0;i<n;i++){ r=r*6364136223846793005ull+1442695040888963407ull; t+=d[(r>>33)%n]; } bs[k]=t/n; }
  qsort(bs,2000,8,cmpd); qsort(d,n,8,cmp_dabs); double top=0; for(int i=0;i<10&&i<n;i++) top+=d[i];
  printf("kld pair %s, %ld positions: NPU prefill %.6f +- %.6f, GPU prefill %.6f +- %.6f (mean +- standard error); paired difference NPU - GPU %+.6f +- %.6f, bootstrap 95 %% interval %+.6f .. %+.6f; "
         "the 10 positions with the largest |difference| sum to %+.6f; top-1 NPU %.3f %% GPU %.3f %% (right only on NPU %ld, only on GPU %ld)\n",
         file,n,ma,sea,mb,seb,md,sed,bs[50],bs[1949],top/n,100.0*ta/n,100.0*tb/n,oa,ob);
  const char*pre=getenv("Q4E_KLD_PAIR"); if(pre&&*pre&&strcmp(pre,"1")){ char fn[600]; const char*bn=strrchr(file,'/'); snprintf(fn,sizeof fn,"%s-%s.tsv",pre,bn?bn+1:file); FILE*o=fopen(fn,"w");
    if(o){ fprintf(o,"i\tkld_npu\tkld_gpu\ttop1_npu\ttop1_gpu\n"); for(long i=0;i<n;i++) fprintf(o,"%ld\t%.6g\t%.6g\t%d\t%d\n",i,KPV[0][i],KPV[3][i],KPS[0][i],KPS[3][i]); fclose(o); printf("kld pair: per-position values in %s\n",fn); } }
  free(d); free(bs); }
static int kld_want(int pos){ return KLD_ON&&pos>=KLD_FIRST&&pos<=KLD_LAST; }

static void embed(int tok,float*out){ deq_row(TEMB->type,tdata(TEMB)+(size_t)tok*(tbytes(TEMB)/TEMB->dim[1]),E,out); }
static double HT[6];   /* host timing per decode step: PLE sync wait, PLE host work + copies, final sync wait, logits readback, argmax, steps */
static struct { float temp,topp; int topk; uint64_t rng; } SMP;   /* serve-mode sampling settings (sample() below) */
#define SMP_KMAX 4096
static int sample(const float*l);
/* ---------------- step 38: two-stage output layer (greedy and sampled decode, MTP verify) ----------------
 * A 4-bit copy of output.weight (q4_0p: blocks of 32 with a least-squares fp16 scale, built at load from the Q8_0 rows; 286 MB next to the 540 MB
 * exact head) gives approximate logits a[]; argmax.comp finds A = max a; lm_select.comp keeps the widest margin d <= D whose rows fit the capacity
 * (histogram, no host round trip) and lists every row with a[i] > A - d; q8_0p_gemv_idx.comp computes the listed rows exactly with q8_0p_gemv's
 * arithmetic (bit-identical).  With E = an error bound on |a - exact| (Q4E_LM4_E, default 1.5; measured max 0.82 on 16 layers), every row off the
 * list has exact < lim = A - d + E.  Greedy: the best listed row is the exact argmax if its value is above lim (else exact full head).
 * Sampling (serve mode, temperature T > 0, D = 2 E + 10 T): lm4_sample() reproduces sample() over the list when it can show the full logits
 * give the same top-k order and top-p cut; else exact full head + sample().  Q4E_LM4=0: exact full head only.  KLD positions always use the exact head.
 * Q4E_LM4_CHECK=1: also runs the exact head per pick and counts misses, the largest |a - exact|, and rescored values that are not bit-identical. */
static CUfunction F_q4h,F_q4h2,F_q8i,F_lsel; static CUdeviceptr w_lm4,dLST,dLOGX; static int LM4_ON,LM4_CAP=1024,LM4_CAPS=4096,LM4_CHK; static float LM4_E=1.5f,LM4_D=0,LM4_DS=10;
static long LM4_N,LM4_FB,LM4_MISS,LM4_NC,LM4_NOTBIT,LM4_SN,LM4_SFB,LM4_GNP; static double LM4_EMAX,LM4_GAPMAX,LM4_T; static int LM4_NCMAX;
#define LM4_LSTB ((size_t)272+8*(size_t)LM4_CAPS)   /* per vector: 272-byte header (count, threshold, bins, histogram: lm_select.comp), ids, exact values */
static uint16_t f2h_rn(float f){ __fp16 h=(__fp16)f; uint16_t u; memcpy(&u,&h,2); return u; }
/* one block of 32 weights -> fp16 scale + 16 bytes of nibbles; least-squares scale over a small search (ggml make_qx_quants style) */
static void lm4_block(const float*w,uint8_t*dh_out,uint8_t*o){
  float amax=0,mx=0; for(int j=0;j<32;j++) if(fabsf(w[j])>amax){ amax=fabsf(w[j]); mx=w[j]; }
  float bestd=0; double best=1e300; if(amax>0) for(int is=-8;is<=8;is++){ float iscale=-(8.0f+0.125f*is)/mx; double sw=0,sq=0;
      int q[32]; for(int j=0;j<32;j++){ int qq=(int)lrintf(w[j]*iscale); q[j]=qq<-8?-8:qq>7?7:qq; sw+=(double)w[j]*q[j]; sq+=(double)q[j]*q[j]; }
      if(sq<=0) continue; float d=h2f(f2h_rn((float)(sw/sq))); if(d==0) continue; double e=0; for(int j=0;j<32;j++){ int qq=(int)lrintf(w[j]/d); qq=qq<-8?-8:qq>7?7:qq; double r=w[j]-d*qq; e+=r*r; }
      if(e<best){ best=e; bestd=d; } }
  uint16_t dh=f2h_rn(bestd); memcpy(dh_out,&dh,2); float d=h2f(dh),id=d!=0?1.0f/d:0; memset(o,0,16);
  for(int j=0;j<32;j++){ int qq=(int)lrintf(w[j]*id); if(qq<-8) qq=-8; if(qq>7) qq=7; o[(j/8)*4+(j%8)/2]|=(uint8_t)((qq+8)<<(4*(j%2))); } }
static const TI*LM4_T8; static uint8_t*LM4_BUF; static int LM4_R0,LM4_NR;
static void*lm4_worker(void*a){ long k=(long)a; const int K=E,nu=K/256,RB8=K/32*34,RB4=nu*144;
  for(int r=(int)k;r<LM4_NR;r+=8){ const uint8_t*src=tdata(LM4_T8)+(size_t)(LM4_R0+r)*RB8; uint8_t*dst=LM4_BUF+(size_t)r*RB4;
    for(int u=0;u<nu;u++) for(int b=0;b<8;b++){ const uint8_t*q=src+(u*8+b)*34; uint16_t h; memcpy(&h,q,2); float d8=h2f(h),w[32]; for(int j=0;j<32;j++) w[j]=d8*(int8_t)q[2+j];
      lm4_block(w,dst+u*144+2*b,dst+u*144+16+16*b); } }
  return 0; }
static void lm4_build(const TI*t){   /* Q8_0 rows (GGML layout) -> q4_0p units (gen_q4_0p.py): 8 fp16 scales, then 8 blocks of 16 bytes; 8 host threads */
  const int K=E,nu=K/256,RB4=nu*144,CR=8192; size_t rows=248320; w_lm4=dalloc(rows*RB4); LM4_BUF=malloc((size_t)RB4*CR); LM4_T8=t;
  for(size_t r0=0;r0<rows;r0+=CR){ LM4_R0=(int)r0; LM4_NR=rows-r0<CR?(int)(rows-r0):CR; pthread_t th[8]; for(long k=0;k<8;k++) pthread_create(&th[k],0,lm4_worker,(void*)k); for(int k=0;k<8;k++) pthread_join(th[k],0);
    CHECK(kuMemcpyHtoD(w_lm4+r0*RB4,LM4_BUF,(size_t)RB4*LM4_NR)); }
  free(LM4_BUF); }
static void gemv_q8(CUdeviceptr w,CUdeviceptr x,CUdeviceptr y,int rows,int K);
static void argmax_n(CUdeviceptr lg,CUdeviceptr part,CUdeviceptr arg,int n);
static int cmp_vi(const void*a,const void*b){ const float*x=a,*y=b; if(x[0]!=y[0]) return x[0]<y[0]?1:-1; int i,j; memcpy(&i,&x[1],4); memcpy(&j,&y[1],4); return i-j; }
/* sample() over the rescored candidates (ids id[], exact values v[], c of them; every other row's exact logit is <= lim).  Returns -1 (RNG untouched)
 * when the full logits could give a different top-k set or top-p cut. */
static int lm4_sample(const int*id,const float*v,int c,float lim){
  int k=SMP.topk>0&&SMP.topk<SMP_KMAX?SMP.topk:SMP_KMAX; static float (*h)[2]; static double*p; if(!h){ h=malloc(sizeof(float)*2*16384); p=malloc(sizeof(double)*16384); }
  int nh=0; for(int i=0;i<c;i++) if(v[i]>lim){ h[nh][0]=v[i]; memcpy(&h[nh][1],&id[i],4); nh++; }
  if(!nh) return -1; qsort(h,nh,sizeof h[0],cmp_vi); int n=nh<k?nh:k,unknown=nh<k?k-nh:0;
  double sum=0; for(int i=0;i<n;i++){ p[i]=exp((double)(h[i][0]-h[0][0])/SMP.temp); sum+=p[i]; }
  if(SMP.topp>0&&SMP.topp<1){ double up=sum+unknown*exp((double)(lim-h[0][0])/SMP.temp),acc=0,acc2=0; int m=0,m2=0;
    while(m<n){ acc+=p[m++]; if(acc>=SMP.topp*sum) break; }
    while(m2<n){ acc2+=p[m2++]; if(acc2>=SMP.topp*up) break; }
    if(acc2<SMP.topp*up||m2!=m) return -1; n=m; sum=acc; }
  else if(unknown) return -1;
  SMP.rng^=SMP.rng>>12; SMP.rng^=SMP.rng<<25; SMP.rng^=SMP.rng>>27; double u=(double)((SMP.rng*0x2545F4914F6CDD1Dull)>>11)/9007199254740992.0*sum;
  int i=0; while(i<n-1&&u>=p[i]){ u-=p[i]; i++; } int r; memcpy(&r,&h[i][1],4); return r; }
/* nv = 1 or 2 vectors at x (stride E floats); lg = scratch logits (nv x 248320), part / ps = argmax partials and their stride per vector,
 * arg = 8 bytes per vector.  out[v] = greedy token of vector v, or the sampled one when SMP.temp > 0. */
static void lm4_pick(int nv,CUdeviceptr x,CUdeviceptr lg,CUdeviceptr part,size_t ps,CUdeviceptr arg,int*out){
  int smp=SMP.temp>0,n=248320,K=E,z=0,one=1,per=AM_PER,G=(n+AM_PER-1)/AM_PER,cap=smp?LM4_CAPS:LM4_CAP,SG=256; float zf=0,D=smp?2*LM4_E+LM4_DS*SMP.temp:LM4_D>0?LM4_D:2*LM4_E;
  CUdeviceptr nul=dPAD; double t0=now();
  LAUNCH(nv==2?F_q4h2:F_q4h,1,128,&w_lm4,&x,&lg,&n,&K);
  for(int b=0;b<nv;b++){ CUdeviceptr lb=lg+(size_t)b*n*4,pb=part+b*ps,ab=arg+b*8,sb=dLST+b*LM4_LSTB,xb=x+(size_t)b*K*4,yb=sb+272+4*(size_t)cap;
    LAUNCH(F_argmax,G,64,&lb,&pb,&ab,&nul,&n,&z,&per,&z,&z,&zf); LAUNCH(F_argmax,1,64,&lb,&pb,&ab,&sb,&G,&one,&per,&one,&z,&zf);
    int m1=1,m2=2; LAUNCH(F_lsel,SG,64,&lb,&ab,&sb,&nul,&n,&cap,&z,&z,&z,&D); LAUNCH(F_lsel,1,64,&lb,&ab,&sb,&nul,&n,&cap,&m1,&z,&z,&D); LAUNCH(F_lsel,SG,64,&lb,&ab,&sb,&nul,&n,&cap,&m2,&z,&z,&D);
    LAUNCH(F_q8i,cap,64,&w_lm,&xb,&yb,&sb,&cap,&K,&z,&z,&z,&zf); }
  CHECK(kuCtxSynchronize()); static uint8_t*h; if(!h) h=malloc(2*LM4_LSTB); for(int b=0;b<nv;b++) CHECK(kuMemcpyDtoH(h+b*LM4_LSTB,dLST+b*LM4_LSTB,272+8*(size_t)cap));
  for(int b=0;b<nv;b++){ const uint8_t*hb=h+b*LM4_LSTB; uint32_t c; float th; memcpy(&c,hb,4); memcpy(&th,hb+4,4); const int*id=(const int*)(hb+272); const float*v=(const float*)(hb+272+4*cap); float lim=th+LM4_E+1e-3f*fabsf(th)+1e-3f;   /* every row off the list: exact < lim */
    LM4_N++; LM4_NC+=c; if((int)c>LM4_NCMAX) LM4_NCMAX=c; int r=-1;
    if(c<=(uint32_t)cap&&c>0){ if(smp){ LM4_SN++; r=lm4_sample(id,v,c,lim); if(r<0) LM4_SFB++; }
      else { int best=0; for(uint32_t i=1;i<c;i++) if(v[i]>v[best]||(v[i]==v[best]&&id[i]<id[best])) best=i; if(v[best]>lim) r=id[best]; else LM4_GNP++; } }
    if(r<0){ LM4_FB++; CUdeviceptr xb=x+(size_t)b*K*4; gemv_q8(w_lm,xb,dLOG,n,K);
      if(smp){ static float*fl; if(!fl) fl=malloc(248320*4); CHECK(kuCtxSynchronize()); CHECK(kuMemcpyDtoH(fl,dLOG,n*4)); r=sample(fl); }
      else { argmax_n(dLOG,dPART,dARG+16,n); CHECK(kuCtxSynchronize()); int rr[2]; CHECK(kuMemcpyDtoH(rr,dARG+16,8)); r=rr[0]; } }
    out[b]=r;
    if(LM4_CHK&&c<=(uint32_t)cap){ static float*ex,*ap; if(!ex){ ex=malloc(248320*4); ap=malloc(248320*4); dLOGX=dalloc(248320*4); }
      CUdeviceptr xb=x+(size_t)b*K*4; gemv_q8(w_lm,xb,dLOGX,n,K); CHECK(kuCtxSynchronize()); CHECK(kuMemcpyDtoH(ex,dLOGX,n*4)); CHECK(kuMemcpyDtoH(ap,lg+(size_t)b*n*4,n*4));
      int eb=0,abest=0; for(int i=1;i<n;i++){ if(ex[i]>ex[eb]) eb=i; if(ap[i]>ap[abest]) abest=i; } double em=0; for(int i=0;i<n;i++){ double e=fabs((double)ap[i]-ex[i]); if(e>em) em=e; }
      if(em>LM4_EMAX) LM4_EMAX=em; double gap=ap[abest]-ap[eb]; if(gap>LM4_GAPMAX) LM4_GAPMAX=gap; if(!smp&&eb!=r) LM4_MISS++;
      for(uint32_t i=0;i<c;i++) if(memcmp(&v[i],&ex[id[i]],4)) LM4_NOTBIT++; } }
  LM4_T+=now()-t0; }
static void lm4_report(void){ if(!LM4_N) return; printf("lm4: %ld picks (%ld sampled, %ld of them not provable; greedy not provable %ld), candidates mean %.1f max %d, fallbacks to the full head %ld, %.3f ms per pick (incl. sync + readback)",LM4_N,LM4_SN,LM4_SFB,LM4_GNP,(double)LM4_NC/LM4_N,LM4_NCMAX,LM4_FB,LM4_T/LM4_N*1e3);
  if(LM4_CHK) printf("; check: misses %ld, max |approx - exact| %.4f, max gap of the exact argmax below the approximate max %.4f (greedy D %.2f), rescored values not bit-identical %ld",LM4_MISS,LM4_EMAX,LM4_GAPMAX,LM4_D>0?LM4_D:2*LM4_E+0.5f,LM4_NOTBIT);
  printf("\n"); }
static int step(int t,int want_logits,int pos,float**logits_out){
  bind(0); CUR_T=t; float x1[E]; embed(TOKS[t],x1); for(int s=0;s<HC;s++) memcpy(HOSTX+s*E,x1,E*4); CHECK(kuMemcpyHtoD(dX,HOSTX,HC*E*4)); { double a0=now(); ple_pre(TOKS,t,1); HT[1]+=now()-a0; }
  for(int L=0;L<NLAYERS;L++){
    if(L==PLE_LAYER){ double a0=now(); ple_run(TOKS,t,1,dX); HT[0]+=now()-a0; }
    run_layer(L,pos); }
  if(!want_logits&&!kld_want(t)) return -1;
  HCW hh={w_head_norm,w_head_dn,w_head_up}; hc_mix(&hh,1);
  static int cpu_am=-1, am_check; if(cpu_am<0){ cpu_am=getenv("Q4E_CPU_ARGMAX")!=0; am_check=getenv("Q4E_ARGMAX_CHECK")!=0; }
  if(LM4_ON&&!logits_out&&!kld_want(t)&&!cpu_am&&!am_check){ int best; double c0=now(); lm4_pick(1,dMIX,dLOG,dPART,0,dARG,&best); HT[2]+=now()-c0; HT[5]+=1; return best; }
  gemv_q8(w_lm,dMIX,dLOG,248320,E);
  if(!logits_out&&!kld_want(t)&&!cpu_am&&!(SMP.temp>0)){   /* greedy token on the GPU: read back 4 bytes instead of 1 MB of logits */
    int n=248320,z=0,per=AM_PER,one=1,G=(n+AM_PER-1)/AM_PER; float zf=0; CUdeviceptr nul=dPAD;
    LAUNCH(F_argmax,G,64,&dLOG,&dPART,&dARG,&nul,&n,&z,&per,&z,&z,&zf); LAUNCH(F_argmax,1,64,&dLOG,&dPART,&dARG,&nul,&G,&one,&per,&z,&z,&zf);
    double c0=now(); CHECK(kuCtxSynchronize()); double c1=now(); int best; CHECK(kuMemcpyDtoH(&best,dARG,4)); HT[2]+=c1-c0; HT[3]+=now()-c1; HT[5]+=1;
    if(am_check){ static float*l2; if(!l2) l2=malloc(248320*4); CHECK(kuMemcpyDtoH(l2,dLOG,248320*4)); int b2=0; for(int i=1;i<248320;i++) if(l2[i]>l2[b2]) b2=i;
      if(b2!=best){ fprintf(stderr,"ARGMAX MISMATCH at t=%d: gpu %d cpu %d\n",t,best,b2); exit(6); } }
    return best; }
  double b0=now(); CHECK(kuCtxSynchronize()); double b1=now();
  static float *lg; if(!lg) lg=malloc(248320*4); CHECK(kuMemcpyDtoH(lg,dLOG,248320*4)); double b2=now(); if(kld_want(t)) kld_eval(lg,t); if(logits_out) *logits_out=lg; if(!logits_out&&SMP.temp>0){ HT[2]+=b1-b0; HT[3]+=b2-b1; HT[5]+=1; return sample(lg); }
  int best=0; for(int i=1;i<248320;i++) if(lg[i]>lg[best]) best=i;
  HT[2]+=b1-b0; HT[3]+=b2-b1; HT[4]+=now()-b2; HT[5]+=1; return best; }
static int NOBATCH, SYNC_LAYERS=4;
static int step_batch(int t0,int B,int want_logits,float**logits_out){
  CUR_T=t0; float x1[E];
  for(int b=0;b<B;b++){ embed(TOKS[t0+b],x1); for(int s=0;s<HC;s++) memcpy(HOSTX+((size_t)b*HC+s)*E,x1,E*4); }
  CHECK(kuMemcpyHtoD(bX,HOSTX,(size_t)B*HC*E*4)); ple_pre(TOKS,t0,B); if(SYNC_LAYERS>0&&B>=64) CHECK(kuCtxSynchronize());
  for(int L=0;L<NLAYERS;L++){
    if(L==PLE_LAYER) ple_run(TOKS,t0,B,bX);
    run_layer_b(L,t0,B,t0);
    if(SYNC_LAYERS>0&&B>=64&&L%SYNC_LAYERS==SYNC_LAYERS-1) CHECK(kuCtxSynchronize()); }   /* step 31: bound one GPU submission (msm hangcheck reset the GPU on a ~9 s 512-token, 40-layer submit) */
  if(KLD_ON){ static float*kl; if(!kl) kl=malloc(248320*4); HCW hh={w_head_norm,w_head_dn,w_head_up};
    for(int b=0;b<B;b++){ if(!kld_want(t0+b)) continue; bind(b); hc_mix(&hh,1); gemv_q8(w_lm,dMIX,dLOG,248320,E); CHECK(kuCtxSynchronize()); CHECK(kuMemcpyDtoH(kl,dLOG,248320*4)); kld_eval(kl,t0+b); } }
  if(!want_logits) return -1;
  bind(B-1); HCW hh={w_head_norm,w_head_dn,w_head_up}; hc_mix(&hh,1); gemv_q8(w_lm,dMIX,dLOG,248320,E); CHECK(kuCtxSynchronize());
  static float *lg; if(!lg) lg=malloc(248320*4); CHECK(kuMemcpyDtoH(lg,dLOG,248320*4)); if(logits_out) *logits_out=lg; int best=0; for(int i=1;i<248320;i++) if(lg[i]>lg[best]) best=i; return best; }
/* ---------------- MTP (draft 1, greedy): 2-token verify on the decode arithmetic, and the MTP draft block (blk.40) ----------------
 * Verify runs tokens A (pos) and B (pos+1) through every layer in decode order; the dense GEMVs read their weights once for both
 * (q8_0p_gemv_v2, per-vector arithmetic identical to the 1-vector kernel), everything else runs per token.  GDN layers keep their
 * recurrent state and conv state double-buffered: A reads half cur and writes the other half, B reads that and writes half cur,
 * so after a rejected B the state after A is still there (flip cur).  QSA KV cells and the PLE history ring are rewritten in order. */
static float MTP_P; static double PMIN=0.5;   /* draft confidence gate (env Q4E_PMIN): below it, one plain step instead of the verify (step 24: 0.5 best of 0/0.3/0.5) */ static CUdeviceptr dLOG2,dPART2,dEH,w_eh; static HCW MTPH; static float *MTP_EN,*MTP_HN; static int MTP_ON,V2_OFF,V_YS=12400,V_LIS=512;
static void gemv2x(CUdeviceptr w,CUdeviceptr x,CUdeviceptr y,int rows,int K,int tk){
  if(K<=1024||V2_OFF){ for(int b=0;b<2;b++){ CUdeviceptr xb=x+(size_t)b*K*4,yb=y+(size_t)b*rows*4; if(tk) gemv_tk(w,xb,yb,rows,K); else gemv_q8(w,xb,yb,rows,K); } return; }
  LAUNCH(F_v2,(rows+15)/16,128,&w,&x,&y,&rows,&K); }
static void gemv2(CUdeviceptr w,CUdeviceptr x,CUdeviceptr y,int rows,int K){ gemv2x(w,x,y,rows,K,0); }
static void dgemv2(const Layer*ly,CUdeviceptr w,CUdeviceptr x,CUdeviceptr y,int rows,int K){
  if(!ly->q6){ gemv2(w,x,y,rows,K); return; }
  if(V2_OFF){ for(int b=0;b<2;b++){ CUdeviceptr xb=x+(size_t)b*K*4,yb=y+(size_t)b*rows*4; LAUNCH(F_q6,(rows+31)/32,128,&w,&xb,&yb,&rows,&K); } return; }
  LAUNCH(F_q6v2,(rows+31)/32,128,&w,&x,&y,&rows,&K); }
static void vbind(int b){ bind(b); dY=bY+(size_t)b*V_YS*4; dLI=bLI+(size_t)b*V_LIS*4; }   /* token b of a verify pair: GEMV outputs packed at stride rows */
static void argmax_n(CUdeviceptr lg,CUdeviceptr part,CUdeviceptr arg,int n);
static void argmax_dev(CUdeviceptr lg,CUdeviceptr part,CUdeviceptr arg){ argmax_n(lg,part,arg,248320); }
static void argmax_n(CUdeviceptr lg,CUdeviceptr part,CUdeviceptr arg,int n){ int z=0,per=AM_PER,one=1,G=(n+AM_PER-1)/AM_PER; float zf=0; CUdeviceptr nul=dPAD;
  LAUNCH(F_argmax,G,64,&lg,&part,&arg,&nul,&n,&z,&per,&z,&z,&zf); LAUNCH(F_argmax,1,64,&lg,&part,&arg,&nul,&G,&one,&per,&z,&z,&zf); }
static int GM2_OFF,GD2_OFF; static CUfunction F_gate_mix2,F_gdn_delta2;
static void hc_mix2(const HCW*h,int head){ int e=E,hc=HC,z=0,rows=head?256:260,K=HC*E; float sc=1.0f/HC; V_LIS=rows;
  for(int b=0;b<2;b++){ vbind(b); CUdeviceptr x=dX,xn=dXN,pad=dPAD; LAUNCH(F_norm,HC,64,&x,&h->norm,&xn,&pad,&e,&hc,&z,&z,&z,&EPS); }
  gemv2x(h->wdi,bXN,bLI,rows,K,1);
  if(GM2_OFF){ for(int b=0;b<2;b++){ vbind(b); CUdeviceptr li=dLI,xn=dXN,mix=dMIX; LAUNCH(F_gate_mix,E/8,64,&h->wup,&li,&xn,&mix,&e,&z,&z,&z,&z,&sc); } return; }
  { CUdeviceptr li=bLI,xn=bXN,mix=bMIX; int ls=rows,xs=HC*E,ms=E; LAUNCH(F_gate_mix2,E/8,64,&h->wup,&li,&xn,&mix,&e,&z,&ls,&xs,&ms,&sc); } }
static int OVL_ON,PAIR_OFF,P_GU_RPW=16,P_DN_RPW=64;   /* tok2 kernels: R 8 -> rows per workgroup (env Q4E_PGU_RPW / Q4E_PDN_RPW for sweeps) */
static int OVL_ON_UNUSED; static long OVL_HIST[9]; static CUdeviceptr dITEMS; static CUfunction F_pair,F_k4p,F_k5p,F_d5p;
static void ffn_block2(Layer*y){
  int N=257,K=E,ne=256,nuse=NUSED,nrm=1,z=0,rpe1=FFE,K1=E,rpe2=E,K2=FFE,xs0=0,xs1=FFE,ns=NUSED,sdrows=E,sdK=FFE,shoff=256; float sc1=1.0f; CUdeviceptr nul=0;
  CUdeviceptr gu=y->gu,dn=y->dn; int es1=(int)(y->eb1/16),es2=y->tdn==14?(int)(E*(FFE/256)):(int)(y->eb2/16),mstride=y->gms;
  CUfunction fg=y->tgu==8?F_q8moe:y->tgu==12?F_k4:F_k5, fd=y->tdn==8?F_q8moe:y->tdn==13?F_d5:y->tdn==14?F_k6:F_d4; unsigned rg=MOE_GU_RPW, rd=MOE_DN_RPW, thg=MOE_GU_TH, thd=MOE_DN_TH;
  if(y->tgu==8){ rg=rd=16; thg=thd=128; }
  int pair=!PAIR_OFF&&(y->tgu==12||y->tgu==13);   /* experts routed for both tokens are read once (tok2 kernels) */
  for(int b=0;b<2;b++){ vbind(b); CUdeviceptr x=dMIX; LAUNCH(F_router,257,32,&y->router,&x,&nul,&dLG,&N,&K); LAUNCH(F_topk,1,64,&dLG,&dID,&dW,&dPAD,&ne,&nuse,&nrm,&z,&z,&sc1);
    if(!pair) exp_launch(y,0,gu,dID,x,dGU8,rpe1,K1,es1,xs0,ns,mstride); }
  if(pair){ int st=16; CUdeviceptr ids=bID,it=dITEMS,pad=dPAD,x=bMIX,o=bGU8; LAUNCH(F_pair,1,64,&ids,&it,&pad,&pad,&st,&z,&z,&z,&z,&sc1);
    int np=16|(E/512)<<8|(2*NUSED*FFE/512)<<16; CUfunction f2=y->tgu==12?F_k4p:F_k5p; LAUNCH(f2,(16*2*FFE+P_GU_RPW-1)/P_GU_RPW,thg,&gu,&it,&x,&o,&rpe1,&K1,&es1,&xs0,&np,&mstride); }
  if(OVL_ON){ int ia[16]; CHECK(kuCtxSynchronize()); CHECK(kuMemcpyDtoH(ia,bID,NUSED*4)); CHECK(kuMemcpyDtoH(ia+8,bID+64,NUSED*4)); int o=0; for(int i=0;i<8;i++) for(int j=8;j<16;j++) o+=ia[i]==ia[j]; OVL_HIST[o]++; }
  gemv2(y->w_gu_sh,bMIX,bSGU,2*FFE,E);
  int pdn=pair&&y->tdn==13;
  for(int b=0;b<2;b++){ vbind(b); LAUNCH(F_act,72,64,&dGU8,&dW,&dSGU,&dHH,&z,&z,&z,&z,&z,&sc1); }
  if(pdn){ int np=16|(9*FFE/512)<<8|(9*E/512)<<16; CUdeviceptr it=dITEMS,x=bHH,o=bY9; LAUNCH(F_d5p,(16*E+P_DN_RPW-1)/P_DN_RPW,thd,&dn,&it,&x,&o,&rpe2,&K2,&es2,&xs1,&np,&z); }
  for(int b=0;b<2;b++){ vbind(b);
    if(!pdn) exp_launch(y,1,dn,dID,dHH,dY9,rpe2,K2,es2,xs1,ns,0);
    CUdeviceptr hh8=dHH+(size_t)NUSED*FFE*4, y8=dY9+(size_t)NUSED*E*4; gemv_q8(y->w_dn_sh,hh8,y8,sdrows,sdK);
    LAUNCH(F_comb,32,64,&dY9,&dLG,&dFFN,&dPAD,&shoff,&z,&z,&z,&z,&sc1); } }
static void run_layer2(int L,int pos){
  Layer*y=&LY[L]; int z=0; float sc=1.0f/16.0f;
  hc_mix2(&y->hca,0);
  if(y->gdn){ int R1=12288+64,k2=4096,ba=12288,zoff=8192; float eps=EPS,l2=1e-6f; V_YS=R1;
    dgemv2(y,y->w_qkvzba,bMIX,bY,R1,E);
    if(GD2_OFF){
    for(int b=0;b<2;b++){ vbind(b); int ri=b?1-y->cur:y->cur, wi=b?y->cur:1-y->cur; int cr=ri*(int)CV_N,cw=wi*(int)CV_N,sr=ri*(int)(ST_N/4),sw=wi*(int)(ST_N/4);
      CUdeviceptr yy=dY,pad=dPAD,st=y->state,ao=dATT,fin=dFIN,np=y->gnorm,cs=y->conv_state,pr=y->gparams;
      LAUNCH(F_gdn_pre,65,64,&yy,&pr,&cs,&pad,&ba,&cw,&cr,&z,&z,&l2); LAUNCH(F_gdn_delta,GDN_DELTA_WG,64,&yy,&st,&ao,&yy,&ba,&sw,&sr,&z,&z,&eps);
      LAUNCH(F_gdn_post,32,64,&ao,&yy,&np,&fin,&zoff,&z,&z,&z,&z,&eps); } }
    else { /* conv: A reads half cur, writes the other; B reads that, writes cur.  delta2: state loaded once from cur, A stored to the other half, B to cur */
    for(int b=0;b<2;b++){ vbind(b); int ri=b?1-y->cur:y->cur, wi=b?y->cur:1-y->cur; int cr=ri*(int)CV_N,cw=wi*(int)CV_N; CUdeviceptr yy=dY,pad=dPAD,cs=y->conv_state,pr=y->gparams;
      LAUNCH(F_gdn_pre,65,64,&yy,&pr,&cs,&pad,&ba,&cw,&cr,&z,&z,&l2); }
    { int sa=(1-y->cur)*(int)(ST_N/4),sc=y->cur*(int)(ST_N/4),ys=R1,os=4096; CUdeviceptr yy=bY,st=y->state,ao=bATT; LAUNCH(F_gdn_delta2,GDN_DELTA_WG,64,&yy,&st,&ao,&yy,&ba,&sa,&sc,&ys,&os,&eps); }
    for(int b=0;b<2;b++){ vbind(b); CUdeviceptr yy=dY,ao=dATT,fin=dFIN,np=y->gnorm; LAUNCH(F_gdn_post,32,64,&ao,&yy,&np,&fin,&zoff,&z,&z,&z,&z,&eps); } }
    dgemv2(y,y->w_out,bFIN,bBO,E,k2); }
  else { int R1=9216,k2=4096,voff=MAXCTX*512,H=16,KVH=2,HD=256,maxpos=MAXCTX; float eps=EPS; V_YS=R1;
    dgemv2(y,y->w_qkv,bMIX,bY,R1,E);
    for(int b=0;b<2;b++){ vbind(b); int p=pos+b,plen=p+1; CUdeviceptr yy=dY,pr=y->qparams,q=dQ,kv=y->kv,kk=y->kv,vv=y->kv+(size_t)MAXCTX*512*KVB,at=dATT,ga=dGATE,pad=dPAD;
      LAUNCH(F_qsa_prep,20,64,&yy,&pr,&q,&kv,&p,&voff,&z,&z,&z,&eps); ATT_MASK=qsa_select(y,dMIX,p,1); attn(q,kv,at,plen); ATT_MASK=0; LAUNCH(F_qsa_gate,64,64,&at,&yy,&ga,&pad,&z,&z,&z,&z,&z,&eps); }
    dgemv2(y,y->w_o,bGATE,bBO,E,k2); }
  for(int b=0;b<2;b++){ vbind(b); hc_combine(dBO); }
  hc_mix2(&y->hcf,0); ffn_block2(y);
  for(int b=0;b<2;b++){ vbind(b); hc_combine(dFFN); } }
/* sampling (serve mode; SMP.temp <= 0 = greedy): top-k, then temperature, then top-p over the kept tokens.  Drawing the token after A from the
 * target's distribution and accepting the MTP draft only when the drawn token equals it is exact speculative sampling for a one-token draft. */
static int cmp_cand(const void*a,const void*b){ float x=((const float*)a)[0],y=((const float*)b)[0]; return x<y?1:x>y?-1:0; }
static int sample(const float*l){
  if(!(SMP.temp>0)){ int best=0; for(int i=1;i<248320;i++) if(l[i]>l[best]) best=i; return best; }
  int k=SMP.topk>0&&SMP.topk<SMP_KMAX?SMP.topk:SMP_KMAX; static float h[SMP_KMAX][2]; int n=0;   /* min-heap of the k largest: {logit, id} */
  for(int i=0;i<248320;i++){ float v=l[i]; int j;
    if(n<k){ for(j=n++;j&&h[(j-1)/2][0]>v;j=(j-1)/2){ h[j][0]=h[(j-1)/2][0]; h[j][1]=h[(j-1)/2][1]; } }
    else { if(!(v>h[0][0])) continue; for(j=0;;){ int c=2*j+1; if(c>=n) break; if(c+1<n&&h[c+1][0]<h[c][0]) c++; if(!(h[c][0]<v)) break; h[j][0]=h[c][0]; h[j][1]=h[c][1]; j=c; } }
    h[j][0]=v; h[j][1]=(float)i; }
  qsort(h,n,sizeof h[0],cmp_cand); static double p[SMP_KMAX]; double sum=0; for(int i=0;i<n;i++){ p[i]=exp((double)(h[i][0]-h[0][0])/SMP.temp); sum+=p[i]; }
  if(SMP.topp>0&&SMP.topp<1){ double acc=0; int m=0; while(m<n){ acc+=p[m++]; if(acc>=SMP.topp*sum) break; } n=m; sum=acc; }
  SMP.rng^=SMP.rng>>12; SMP.rng^=SMP.rng<<25; SMP.rng^=SMP.rng>>27; double u=(double)((SMP.rng*0x2545F4914F6CDD1Dull)>>11)/9007199254740992.0*sum;
  int i=0; while(i<n-1&&u>=p[i]){ u-=p[i]; i++; } return (int)h[i][1]; }
/* verify: tokens TOKS[t], TOKS[t+1] at positions pos, pos+1; out[b] = greedy next token after token b; residuals h stay in bX slots 0 and 1 */
static void step2(int t,int pos,int*out){
  float x1[E]; for(int b=0;b<2;b++){ embed(TOKS[t+b],x1); for(int s=0;s<HC;s++) memcpy(HOSTX+((size_t)b*HC+s)*E,x1,E*4); }
  CHECK(kuMemcpyHtoD(bX,HOSTX,(size_t)2*HC*E*4)); ple_pre(TOKS,t,2);
  for(int L=0;L<NLAYERS;L++){
    if(L==PLE_LAYER) ple_run(TOKS,t,2,bX);
    run_layer2(L,pos); }
  HCW hh={w_head_norm,w_head_dn,w_head_up}; hc_mix2(&hh,1);
  if(LM4_ON&&!kld_want(t)&&!kld_want(t+1)){ const size_t ps=((248320/AM_PER+1)*16+255)&~255ul; lm4_pick(2,bMIX,dLOG2,dPART2,ps,dARG,out); return; }
  gemv2(w_lm,bMIX,dLOG2,248320,E);
  if(!(SMP.temp>0)&&!kld_want(t)&&!kld_want(t+1)){ const size_t ps=((248320/AM_PER+1)*16+255)&~255ul; int r4[4];
    for(int b=0;b<2;b++) argmax_dev(dLOG2+(size_t)b*248320*4,dPART2+b*ps,dARG+b*8);
    CHECK(kuCtxSynchronize()); CHECK(kuMemcpyDtoH(r4,dARG,16)); out[0]=r4[0]; out[1]=r4[2]; return; }
  CHECK(kuCtxSynchronize()); static float*lg; if(!lg) lg=malloc((size_t)2*248320*4); CHECK(kuMemcpyDtoH(lg,dLOG2,(size_t)2*248320*4));
  for(int b=0;b<2;b++){ const float*l=lg+(size_t)b*248320; if(kld_want(t+b)) kld_eval(l,t+b); out[b]=sample(l); } }
static void load_mtp(void){ load_layer(ML,0); w_eh=up_q8_1(tgetf(ML,"nextn.eh_proj.weight"));
  MTP_EN=malloc(E*4); memcpy(MTP_EN,tdata(tgetf(ML,"nextn.enorm.weight")),E*4); MTP_HN=malloc(HC*E*4); memcpy(MTP_HN,tdata(tgetf(ML,"nextn.hnorm.weight")),HC*E*4);
  MTPH.norm=up_f32(tgetf(ML,"nextn.hc_head_norm.weight")); MTPH.wdi=up_q8_1(tgetf(ML,"nextn.hc_head_down.weight")); MTPH.wup=up_q8_1(tgetf(ML,"nextn.hc_head_up.weight")); dEH=dalloc((size_t)HC*2*E*4); }
/* --draft-vocab FILE (step 28): the draft head computes logits only for the tokens set in FILE (bitmap of n_vocab bits, moe/tools/draft_vocab.py),
 * from a copy of their lm_head rows (w_lmd, DV_N rows; DV_N % 32 == 0).  The draft is the argmax over that subset (DV_IDS maps back), its confidence the
 * softmax over the subset.  The target's lm_head stays full, so the output is unchanged; only drafts of tokens outside the set are lost. */
static CUdeviceptr w_lmd; static int*DV_IDS,DV_N; static const char*DVFILE;
static void load_draft_vocab(void){ FILE*f=fopen(DVFILE,"rb"); if(!f){ perror(DVFILE); exit(2);} static uint8_t bm[(248320+7)/8]; if(fread(bm,1,sizeof bm,f)!=sizeof bm||fgetc(f)!=EOF){ fprintf(stderr,"%s: not a %d-bit draft vocabulary\n",DVFILE,248320); exit(2);} fclose(f);
  DV_IDS=malloc(248320*4); for(int i=0;i<248320;i++) if(bm[i>>3]>>(i&7)&1) DV_IDS[DV_N++]=i; if(DV_N%32||!DV_N){ fprintf(stderr,"%s: %d tokens, need a multiple of 32\n",DVFILE,DV_N); exit(2);}
  const TI*t=tget("output.weight"); const size_t RB=(size_t)E/32*34; if(t->type!=8||tbytes(t)!=RB*248320){ fprintf(stderr,"output.weight: not Q8_0 %d x 248320\n",E); exit(2);}
  w_lmd=dalloc(RB*DV_N); const int CR=4096; uint8_t*raw=malloc(RB*CR),*tmp=malloc(RB*CR);
  for(int r0=0;r0<DV_N;r0+=CR){ int nr=DV_N-r0<CR?DV_N-r0:CR; for(int r=0;r<nr;r++) memcpy(raw+RB*r,tdata(t)+RB*DV_IDS[r0+r],RB); q8_0_repack_units(tmp,raw,RB*nr/272); CHECK(kuMemcpyHtoD(w_lmd+RB*r0,tmp,RB*nr)); }
  free(raw); free(tmp); printf("draft vocabulary %s: %d of 248320 tokens, draft lm_head %.0f MiB\n",DVFILE,DV_N,RB*DV_N/1048576.0); }
/* MTP block at position pos on (token tok, target residual h of the previous position; h = NULL -> zeros, as llama.cpp for position 0).
 * Writes the block's KV cell pos; with want, returns the greedy draft token (the block's own hc head, then the shared lm_head). Uses bind slot 2. */
static int mtp_step(int tok,const float*h,int pos,int want){
  bind(2); float e[E]; static float x[HC*2*E]; embed(tok,e);
  double ss=0; for(int i=0;i<E;i++) ss+=(double)(e[i]*e[i]); float r=1.0f/sqrtf((float)(ss/E)+EPS);
  double sh=0; if(h) for(int i=0;i<HC*E;i++) sh+=(double)(h[i]*h[i]); float rh=h?1.0f/sqrtf((float)(sh/(HC*E))+EPS):0.f;
  for(int s=0;s<HC;s++){ float*o=x+(size_t)s*2*E; for(int i=0;i<E;i++) o[i]=e[i]*r*MTP_EN[i]; for(int i=0;i<E;i++) o[E+i]=h?h[s*E+i]*rh*MTP_HN[s*E+i]:0.f; }
  CHECK(kuMemcpyHtoD(dEH,x,sizeof x));
  gemv2(w_eh,dEH,dX,E,2*E); gemv2(w_eh,dEH+(size_t)2*2*E*4,dX+(size_t)2*E*4,E,2*E);
  run_layer(ML,pos);
  if(!want) return -1;
  hc_mix(&MTPH,1); if(DV_N){ gemv_q8(w_lmd,dMIX,dLOG,DV_N,E); argmax_n(dLOG,dPART,dARG,DV_N); } else { gemv_q8(w_lm,dMIX,dLOG,248320,E); argmax_dev(dLOG,dPART,dARG); }
  CHECK(kuCtxSynchronize()); int r2[2]; CHECK(kuMemcpyDtoH(r2,dARG,8)); memcpy(&MTP_P,&r2[1],4); return DV_N?DV_IDS[r2[0]]:r2[0]; }
/* MTP catch-up over the prompt, batched: cells 0..nprompt-1 of the MTP block from (TOKS[q], h_{q-1}) as mtp_step builds them, eh_proj as an int8 GEMM over
 * all streams, then the block through the batched layer path (int8 activations, like the prefill; only the block's KV cells and so the drafts depend on it,
 * the emitted tokens stay those of plain decode).  Chunks of BMAX/2 tokens (bGT holds the inputs, dXQ their quantized form).  Q4E_MTPCU_OLD=1: per token. */
static void mtp_catchup_b(int start,int end,const float*HPR,const float*hprev){   /* HPR = residuals of positions start..end-1, hprev = h_{start-1} (NULL at 0) */
  int CB=BMAX/2; float*xb=malloc((size_t)CB*HC*2*E*4), e[E];
  for(int t0=start;t0<end;t0+=CB){ int B=end-t0<CB?end-t0:CB;
    for(int b=0;b<B;b++){ int q=t0+b; const float*h=q==start?hprev:HPR+(size_t)(q-1-start)*HC*E; float*x=xb+(size_t)b*HC*2*E; embed(TOKS[q],e);
      double ss=0; for(int i=0;i<E;i++) ss+=(double)(e[i]*e[i]); float r=1.0f/sqrtf((float)(ss/E)+EPS);
      double sh=0; if(h) for(int i=0;i<HC*E;i++) sh+=(double)(h[i]*h[i]); float rh=h?1.0f/sqrtf((float)(sh/(HC*E))+EPS):0.f;
      for(int s=0;s<HC;s++){ float*o=x+(size_t)s*2*E; for(int i=0;i<E;i++) o[i]=e[i]*r*MTP_EN[i]; for(int i=0;i<E;i++) o[E+i]=h?h[s*E+i]*rh*MTP_HN[s*E+i]:0.f; } }
    CHECK(kuMemcpyHtoD(bGT,xb,(size_t)B*HC*2*E*4));
    quant_bx(bGT,2*E,2*E,B*HC,0,0.0f,dXQ); gemm_bx(w_eh,dXQ,2*E/256*88,bX,E,E,2*E,B*HC);
    run_layer_b(ML,t0,B,t0); }
  free(xb); }
static void reset_state(void){ for(int L=0;L<NLAYERS;L++) if(LY[L].gdn){ CHECK(kuMemsetD8(LY[L].state,0,2*ST_N*4)); CHECK(kuMemsetD8(LY[L].conv_state,0,2*CV_N*4)); LY[L].cur=0; } memset(PLE_HIST,0,(size_t)10*8192*4); if(dPLEW) CHECK(kuMemsetD8(dPLEW,0,(size_t)PLE_R*8192*4)); CHECK(kuCtxSynchronize()); }
/* decode after a prefill: cur = greedy token after the prompt (positions 0..nprompt-1), HPR = target residuals of the prompt (for the MTP catch-up).
 * Plain: one step per token.  MTP (draft 1, greedy): draft d with the MTP block at n+1 on (cur, h_n); verify [cur, d] at n+1, n+2; accept if the target's
 * token after cur is d (2 tokens, then the MTP catch-up cell n+2 on (d, h_{n+1})), else 1 token and the GDN state halves flip back.  Output = plain decode. */
typedef struct { int n,pos; long ndr,nac,nver,ngate,hd[10],ha[10],lkg,lkga,lko,lkoa; double td,tv,tc,tcu,tp; } GenStat;
/* Prompt-lookup drafts (Q4E_LOOKUP=1, idea from the EwokOS llm LLM_SPEC): the longest earlier occurrence of the last tokens (at least LK_NG, ties ->
 * most recent) proposes the token that followed it.  It replaces the MTP draft (a) when the MTP confidence is below PMIN (instead of a plain step) or
 * (b) when the match is at least LK_OVR tokens long and disagrees with the MTP draft.  The verify is the same 2-token step, so the output stays plain decode. */
static int LOOKUP,LK_NG=3,LK_OVR=8;
static int lookup_draft(const int*t,int n,int*mlen){   /* t[0..n-1] known, propose t[n]; returns -1 if no match of >= LK_NG */
  int best=-1,bl=0; if(n<LK_NG+1) return -1;
  for(int j=n-2;j>=LK_NG-1;j--){ if(t[j]!=t[n-1]) continue; int l=1; while(l<64&&j-l>=0&&t[j-l]==t[n-1-l]) l++; if(l>bl){ bl=l; best=t[j+1]; if(l>=64) break; } }
  if(bl<LK_NG) return -1; *mlen=bl; return best; }
static double gen_tokens(int cur,int nprompt,const float*HPR,int gen,int mtp,int*ids,GenStat*st){
  memset(st,0,sizeof *st); double tg=0; int pos=nprompt;
  if(mtp){ double c0=now(); if(getenv("Q4E_MTPCU_OLD")||NOBATCH) for(int q=0;q<nprompt;q++) mtp_step(TOKS[q],q?HPR+(size_t)(q-1)*HC*E:0,q,0); else mtp_catchup_b(0,nprompt,HPR,0); CHECK(kuCtxSynchronize()); st->tcu=now()-c0; printf("mtp catch-up over the prompt: %.3f s\n",st->tcu); }
  if(mtp&&gen){ int n=nprompt-1; static float*hp,*h2; if(!hp){ hp=malloc(HC*E*4); h2=malloc(2*HC*E*4); } memcpy(hp,HPR+(size_t)n*HC*E,HC*E*4); int g=0; double s0=now();
    while(g<gen&&n+3<MAXCTX){ double a=now(); int d=mtp_step(cur,hp,n+1,1); float pd=MTP_P; int bin=pd>=1.f?9:(int)(pd*10); st->ndr++; st->hd[bin]++; double b=now(); st->td+=b-a; TOKS[n+1]=cur;
      int lk=0; if(LOOKUP){ int ml=0, L=lookup_draft(TOKS,n+2,&ml);
        if(L>=0&&pd<PMIN){ lk=1; d=L; st->lkg++; } else if(L>=0&&LK_OVR>0&&ml>=LK_OVR&&L!=d){ lk=2; d=L; st->lko++; } }
      if(pd<PMIN&&!lk){ /* low draft confidence: one plain decode step instead of the 2-token verify (the draft's KV cell n+1 is already right) */
        int y=step(n+1,1,n+1,0); CHECK(kuMemcpyDtoH(hp,bX,(size_t)HC*E*4)); st->ngate++; st->tp+=now()-b; if(y==d) st->ha[bin]++;
        if(ids) ids[g]=y; printf("gen %d: id %d\n",g++,y); n+=1; cur=y; fflush(stdout); continue; }
      TOKS[n+2]=d; int yv[2]; step2(n+1,n+1,yv); CHECK(kuMemcpyDtoH(h2,bX,(size_t)2*HC*E*4)); double c=now(); st->tv+=c-b; st->nver++;
      if(yv[0]==d){ st->nac++; if(!lk) st->ha[bin]++; else if(lk==1) st->lkga++; else st->lkoa++; if(ids) ids[g]=d; printf("gen %d: id %d\n",g++,d); if(g<gen){ if(ids) ids[g]=yv[1]; printf("gen %d: id %d\n",g++,yv[1]); } double c1=now(); mtp_step(d,h2,n+2,0); st->tc+=now()-c1; n+=2; cur=yv[1]; memcpy(hp,h2+HC*E,HC*E*4); }
      else { if(ids) ids[g]=yv[0]; printf("gen %d: id %d\n",g++,yv[0]); for(int L=0;L<NLAYERS;L++) if(LY[L].gdn) LY[L].cur^=1; n+=1; cur=yv[0]; memcpy(hp,h2,HC*E*4); }
      fflush(stdout); }
    tg=now()-s0; st->n=g; st->pos=n+1;
    printf("mtp (pmin %.2f): %ld drafts, %ld verified, %ld accepted (%.1f %% of verified), %ld gated to a plain step; draft %.1f ms, verify %.1f ms, gated step %.1f ms\n",PMIN,st->ndr,st->nver,st->nac,st->nver?100.0*st->nac/st->nver:0,st->ngate,st->td/st->ndr*1e3,st->nver?st->tv/st->nver*1e3:0,st->ngate?st->tp/st->ngate*1e3:0);
    if(LOOKUP) printf("lookup drafts (min match %d): %ld instead of a gated plain step, %ld accepted; %ld overriding the MTP draft (match >= %d), %ld accepted\n",LK_NG,st->lkg,st->lkga,st->lko,LK_OVR,st->lkoa);
    printf("mtp draft confidence bins (drafts / draft == target token):"); for(int i=0;i<10;i++) printf(" [%.1f) %ld/%ld",(i+1)/10.0,st->hd[i],st->ha[i]); printf("\n"); return tg; }
  for(int g=0;g<gen;g++){ TOKS[pos]=cur; double s=now(); cur=step(pos,1,pos,0); tg+=now()-s; if(ids) ids[g]=cur; printf("gen %d: id %d\n",g,cur); fflush(stdout); pos++; }
  st->n=gen; st->pos=pos; return tg; }
/* --prompts FILE: one prompt per line (comma-separated ids).  Per prompt: batched prefill + plain decode of GEN tokens, then the same with MTP once per
 * draft-confidence threshold in env Q4E_PMIN_LIST (default "0" = always verify); ids compared with the plain run. */
static void run_prompts(const char*path,int gen){
  FILE*f=fopen(path,"r"); if(!f){ perror(path); exit(2); } static char line[65536]; int np=0; double pl[8]; int lkm[8]; int npl=0, lk0=LOOKUP;
  { const char*e=getenv("Q4E_PMIN_LIST"); char buf[256]; char dflt[32]; snprintf(dflt,sizeof dflt,"%g",PMIN); snprintf(buf,sizeof buf,"%s",e?e:dflt); for(char*t=strtok(buf,",");t&&npl<8;t=strtok(0,",")){ lkm[npl]=strchr(t,'L')?1:LOOKUP; pl[npl++]=atof(t); } }   /* "0.5L" = that mode with prompt-lookup drafts */
  double sum[9]={0},tpl=1; long tdr[9]={0},tac[9]={0},tver[9]={0}; int*a=malloc(gen*4),*b=malloc(gen*4); float*H=0;
  while(fgets(line,sizeof line,f)){ int n=0; for(char*t=strtok(line,",[] \n");t;t=strtok(0,",[] \n")) TOKS[n++]=atoi(t); if(n<1) continue; if(n+gen+4>MAXCTX){ fprintf(stderr,"prompt of %d tokens + %d does not fit --ctx %d\n",n,gen,MAXCTX); exit(2); } static int p0[CTX_LIMIT+16]; memcpy(p0,TOKS,n*4); H=realloc(H,(size_t)(n+1)*HC*E*4);
    for(int m=0;m<=npl;m++){ memcpy(TOKS,p0,n*4); reset_state(); int cur=-1; float*lg; double t0=now(); if(m){ PMIN=pl[m-1]; LOOKUP=lkm[m-1]; }
      for(int t=0;t<n;){ int B=n-t<BMAX?n-t:BMAX; int last=(t+B==n); cur=step_batch(t,B,last,&lg); CHECK(kuCtxSynchronize()); CHECK(kuMemcpyDtoH(H+(size_t)t*HC*E,bX,(size_t)B*HC*E*4)); t+=B; }
      double tp=now()-t0; GenStat st; double tm=gen_tokens(cur,n,H,gen,m>0,m?b:a,&st); sum[m]+=tm; tdr[m]+=st.ndr; tac[m]+=st.nac; tver[m]+=st.nver;
      int same=!m||(st.n==gen&&!memcmp(a,b,gen*4)); if(!m) tpl=tm;
      if(!m) printf("PROMPT %d plain: %d prompt tokens, prefill %.2f tok/s, decode %.2f tok/s (%d tokens)\n",np,n,n/tp,st.n/tm,st.n);
      else printf("PROMPT %d MTP pmin %.2f%s: decode %.2f tok/s (x%.3f vs plain), drafts %ld, verified %ld, accepted %ld (%.1f %% of drafts), ids %s\n",np,PMIN,LOOKUP?" +lookup":"",st.n/tm,tpl/tm,st.ndr,st.nver,st.nac,100.0*st.nac/(st.ndr?st.ndr:1),same?"IDENTICAL":"DIFFERENT");
      fflush(stdout); }
    np++; }
  printf("PROMPTS TOTAL (%d prompts x %d tokens): plain %.2f tok/s",np,gen,np*gen/sum[0]);
  for(int m=1;m<=npl;m++) printf(" | MTP pmin %.2f%s: %.2f tok/s (x%.3f), accepted %.1f %% of drafts",pl[m-1],lkm[m-1]?" +lookup":"",np*gen/sum[m],sum[0]/sum[m],100.0*tac[m]/(tdr[m]?tdr[m]:1)); printf("\n"); LOOKUP=lk0; fclose(f); free(a); free(b); free(H); }
static void run_kld(const char*path,int maxchunks){
  FILE*f=fopen(path,"rb"); if(!f){ perror(path); exit(2);} char mg[8]; int nctx,nvoc,nch; if(fread(mg,1,8,f)!=8||memcmp(mg,"_logits_",8)){ fprintf(stderr,"not a kld base file\n"); exit(2);}
  if(fread(&nctx,4,1,f)!=1||fread(&nvoc,4,1,f)!=1||fread(&nch,4,1,f)!=1) exit(2); if(nvoc!=248320||nctx>MAXCTX||nctx>4096){ fprintf(stderr,"kld: n_ctx %d n_vocab %d unsupported\n",nctx,nvoc); exit(2);}
  int*toks=malloc((size_t)nch*nctx*4); if(fread(toks,4,(size_t)nch*nctx,f)!=(size_t)nch*nctx) exit(2);
  KLD_NV=2*((nvoc+1)/2)+4; int first=nctx/2, nrow=nctx-1-first;
  long hdr=ftell(f); fseek(f,0,SEEK_END); long flen=ftell(f); const uint8_t*fmap=mmap(0,flen,PROT_READ,MAP_PRIVATE,fileno(f),0); if(fmap==MAP_FAILED){ perror("kld: mmap"); exit(2); }   /* page cache, not 1 GB per chunk of anonymous memory */ if(maxchunks<=0||maxchunks>nch) maxchunks=nch;
  printf("kld: %s n_ctx %d chunks %d (using %d), scoring positions %d..%d, path %s\n",path,nctx,nch,maxchunks,first,nctx-2,NOBATCH==2?"MTP verify (2-token decode GEMV)":NOBATCH?"decode (per-token GEMV)":"batched prefill (int8 GEMM)");
  KLD_ON=1; KLD_FIRST=first; KLD_LAST=nctx-2; double t0=now();
  FILE*fs=0; if(getenv("Q4E_KLD_SAVE")){ fs=fopen(getenv("Q4E_KLD_SAVE"),"wb"); if(!fs){ perror("Q4E_KLD_SAVE"); exit(2);} fwrite("_logits_",1,8,fs); fwrite(&nctx,4,1,fs); fwrite(&nvoc,4,1,fs); fwrite(&maxchunks,4,1,fs);
    fwrite(toks,4,(size_t)maxchunks*nctx,fs); KLD_SAVEBUF=calloc((size_t)nrow*KLD_NV,2); printf("kld: saving our log-probs to %s\n",getenv("Q4E_KLD_SAVE")); }
  for(int c=0;c<maxchunks;c++){ const size_t cb=(size_t)nrow*KLD_NV*2; if(hdr+(long)(c+1)*(long)cb>flen){ fprintf(stderr,"kld: short file\n"); exit(2);} KLD_BASE=(void*)(fmap+hdr+(size_t)c*cb); memcpy(TOKS,toks+(size_t)c*nctx,(size_t)nctx*4); reset_state();
    if(NOBATCH==2){ for(int t=0;t<nctx-1;){ if(t+1<nctx-1){ int o[2]; step2(t,t,o); t+=2; } else { step(t,0,t,0); t++; } } }
    else if(NOBATCH){ for(int t=0;t<nctx-1;t++) step(t,0,t,0); } else { for(int t=0;t<nctx-1;){ int B=nctx-1-t<BMAX?nctx-1-t:BMAX; step_batch(t,B,0,0); t+=B; } }
    if(fs) fwrite(KLD_SAVEBUF,2,(size_t)nrow*KLD_NV,fs);
    printf("kld: chunk %d done, running mean KLD %.6f, same top %.2f%%, PPL ours %.4f base %.4f (%.1f s)\n",c,K_kld/K_n,100.0*K_same/K_n,exp(K_nll/K_n),exp(K_nllb/K_n),now()-t0); fflush(stdout); }
  double ppl=exp(K_nll/K_n),pplb=exp(K_nllb/K_n);
  printf("KLD RESULT: positions %ld | mean KLD %.6f | max KLD %.4f (pos %d) | same top-1 %.3f%% | PPL ours %.4f llama.cpp %.4f (ratio %.5f) | RMS dp %.4f%% max |dp| %.4f\n",K_n,K_kld/K_n,K_kldmax,K_kldmax_pos,100.0*K_same/K_n,ppl,pplb,ppl/pplb,100*sqrt(K_pd2/K_n),K_maxpd);
  printf("KLD by position quarter (%d..%d):",first,nctx-2); for(int q=0;q<4;q++) printf("  [%d] mean %.6f top1 %.2f%%",q,K_bk[q]/K_bn[q],100.0*K_bs[q]/K_bn[q]); printf("\n");
  if(fs){ fclose(fs); free(KLD_SAVEBUF); KLD_SAVEBUF=0; }
  munmap((void*)fmap,flen); fclose(f); free(toks); KLD_BASE=0; }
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
  CUdeviceptr gu=y->gu,dn=y->dn; int es1=(int)(y->eb1/16),es2=y->tdn==14?(int)(E*(FFE/256)):(int)(y->eb2/16),mstride=y->gms;
  CUdeviceptr x=dMIX;
  int*ids=malloc((size_t)N*NUSED*4); srand(7); for(int i=0;i<N;i++) for(int s=0;s<NUSED;s++){ int e,dup; do{ e=rand()%NEXP; dup=0; for(int t=0;t<s;t++) dup|=ids[i*NUSED+t]==e; }while(dup); ids[i*NUSED+s]=e; }
  CUdeviceptr dids=dalloc((size_t)N*NUSED*4); CHECK(kuMemcpyHtoD(dids,ids,(size_t)N*NUSED*4)); free(ids);
  printf("kbench layer %d (%s, gate/up type %d, down type %d): phases A..F below, read the KUDA_VK_PROF table per phase\n",L,y->gdn?"GDN":"QSA",y->tgu,y->tdn); fflush(stdout);
  const char*ph=getenv("KBENCH_PHASE"); char P=ph?ph[0]:'A';
  for(int i=0;i<N;i++){ CUdeviceptr id1=dids, idn=dids+(size_t)(i%N)*NUSED*4;
    switch(P){
    case 'A': if(y->gdn) dgemv(y,y->w_out,dFIN,dBO,E,4096); else dgemv(y,y->w_o,dGATE,dBO,E,4096); break;           /* out projection alone */
    case 'B': exp_launch(y,0,gu,id1,x,dGU8,rpe1,K1,es1,xs0,ns,mstride); break;   /* gate+up, same 8 experts */
    case 'C': exp_launch(y,0,gu,idn,x,dGU8,rpe1,K1,es1,xs0,ns,mstride); break;   /* gate+up, new experts each launch */
    case 'D': exp_launch(y,1,dn,id1,dHH,dY9,rpe2,K2,es2,xs1,ns,0); break;            /* down, same experts */
    case 'E': exp_launch(y,1,dn,idn,dHH,dY9,rpe2,K2,es2,xs1,ns,0); break;            /* down, new experts each launch */
    case 'F': gemv_tk(y->hca.wdi,dXN,dLI,260,HC*E); break;
    case 'G': { int zoff=8192; float eps=EPS; CUdeviceptr ao=dATT,yy=dY,np=y->gnorm,fin=dFIN; LAUNCH(F_gdn_post,32,64,&ao,&yy,&np,&fin,&zoff,&z,&z,&z,&z,&eps); dgemv(y,y->w_out,dFIN,dBO,E,4096); } break;  /* decode order: gdn_post -> out proj */
    case 'H': { int e=E,hc=HC; CUdeviceptr xx=dX,xn=dXN,pad=dPAD; LAUNCH(F_norm,HC,64,&xx,&y->hca.norm,&xn,&pad,&e,&hc,&z,&z,&z,&EPS); gemv_tk(y->hca.wdi,dXN,dLI,260,HC*E); } break;  /* hc_norm -> down_inject */
    case 'J': { static const int gl[4]={0,1,2,4}; Layer*q=&LY[gl[i&3]]; dgemv(q,q->w_out,dFIN,dBO,E,4096); } break;  /* out proj rotating over 4 GDN layers (cold weights, as in decode) */
    case 'K': { static const int gl[4]={0,1,2,4}; Layer*q=&LY[gl[i&3]]; gemv_tk(q->hca.wdi,dXN,dLI,260,HC*E); } break;
    case 'L': { int ba=12288,zoff=8192; float eps=EPS; CUdeviceptr yy=dY,st=y->state,ao=dATT,fin=dFIN,np=y->gnorm; LAUNCH(F_gdn_delta,GDN_DELTA_WG,64,&yy,&st,&ao,&yy,&ba,&z,&z,&z,&z,&eps);
      LAUNCH(F_gdn_post,32,64,&ao,&yy,&np,&fin,&zoff,&z,&z,&z,&z,&eps); dgemv(y,y->w_out,dFIN,dBO,E,4096); } break;  /* gdn_delta -> gdn_post -> out proj */
    case 'M': { int ba=12288; float eps=EPS; CUdeviceptr yy=dY,st=y->state,ao=dATT; LAUNCH(F_gdn_delta,GDN_DELTA_WG,64,&yy,&st,&ao,&yy,&ba,&z,&z,&z,&z,&eps); } break;  /* gdn_delta alone */
    case 'I': { int e=E,hc=HC; CUdeviceptr xx=dX,xn=dXN,pad=dPAD; LAUNCH(F_norm,HC,64,&xx,&y->hca.norm,&xn,&pad,&e,&hc,&z,&z,&z,&EPS); dgemv(y,y->w_out,dFIN,dBO,E,4096); } break;  /* tiny unrelated kernel -> out proj */                                                                          /* hc down_inject */
    }
    if(i%64==63) CHECK(kuCtxSynchronize()); }
  CHECK(kuCtxSynchronize()); printf("kbench phase %c done\n",P); }
#include "serve.h"
static void*rdfile(const char*dir,const char*name,size_t*n){ char p[512]; snprintf(p,sizeof p,"%s/%s",dir,name); FILE*f=fopen(p,"rb"); if(!f) return 0; fseek(f,0,SEEK_END); long sz=ftell(f); fseek(f,0,SEEK_SET); void*b=malloc(sz); if(fread(b,1,sz,f)!=(size_t)sz) exit(3); fclose(f); if(n)*n=sz; return b; }
static const char*LORAFILE;
int main(int argc,char**argv){
  if(argc<4){ fprintf(stderr,"usage: q4e MODEL IMAGE --ids a,b,c [--gen N] [--layers NL] [--check DIR] [--stream-from L] [--cap-gb G]\n"); return 2; }
  int ntok=0,gen=0,SERVE=0; const char*KLDFILES[8]; int NKLD=0,KLDCH=0,BBENCH=0,KBENCH=0,KLDBOTH=0,KLDV2=0; const char*PROMPTS=0; for(int i=3;i<argc;i++){ if(!strcmp(argv[i],"--ids")){ char*s=strdup(argv[++i]); for(char*t=strtok(s,",");t;t=strtok(0,",")) TOKS[ntok++]=atoi(t); } else if(!strcmp(argv[i],"--gen")) gen=atoi(argv[++i]); else if(!strcmp(argv[i],"--layers")) NLAYERS=atoi(argv[++i]);
    else if(!strcmp(argv[i],"--check")) CHECKDIR=argv[++i]; else if(!strcmp(argv[i],"--ctx")){ MAXCTX=atoi(argv[++i]); if(MAXCTX<64||MAXCTX>CTX_LIMIT){ fprintf(stderr,"--ctx 64..%d\n",CTX_LIMIT); exit(2);} } else if(!strcmp(argv[i],"--stream-from")) STREAM_FROM=atoi(argv[++i]); else if(!strcmp(argv[i],"--nobatch")) NOBATCH=1; else if(!strcmp(argv[i],"--nogroup")) NOGROUP=1; else if(!strcmp(argv[i],"--cmp")) CMPL=atoi(argv[++i]); else if(!strcmp(argv[i],"--bbench")) BBENCH=1; else if(!strcmp(argv[i],"--kbench")) KBENCH=atoi(argv[++i])+1; else if(!strcmp(argv[i],"--kld-both")) KLDBOTH=1; else if(!strcmp(argv[i],"--mtp")) MTP_ON=1; else if(!strcmp(argv[i],"--serve")) SERVE=1; else if(!strcmp(argv[i],"--draft-vocab")) DVFILE=argv[++i]; else if(!strcmp(argv[i],"--prompts")) PROMPTS=argv[++i]; else if(!strcmp(argv[i],"--kld-v2")) KLDV2=1; else if(!strcmp(argv[i],"--kld")&&NKLD<8) KLDFILES[NKLD++]=argv[++i]; else if(!strcmp(argv[i],"--kld-chunks")) KLDCH=atoi(argv[++i]); else if(!strcmp(argv[i],"--cap-gb")) CAPBYTES=(size_t)(atof(argv[++i])*1024*1024*1024); else if(!strcmp(argv[i],"--lora")) LORAFILE=argv[++i]; else if(!strcmp(argv[i],"--lora-scale")) LORA_SCALE=atof(argv[++i]); }
  double t0=now(); if(SERVE) serve_redirect(); gguf_open(argv[1]); if(LORAFILE) lora_open(LORAFILE);
  QSA_DENSE=getenv("Q4E_QSA_DENSE")!=0||getenv("Q4E_PFACHK")!=0||getenv("Q4E_PFA_OLD")!=0||getenv("Q4E_DECATT_OLD")!=0||getenv("Q4E_PERTOK")!=0; if(getenv("Q4E_PFACFG")){ int tk=4; sscanf(getenv("Q4E_PFACFG"),"%*d %*d %d",&tk); if(tk!=4&&!getenv("Q4E_QSA_DENSE")){ fprintf(stderr,"the QSA selection needs 4-key tiles (Q4E_PFACFG third value 4), or Q4E_QSA_DENSE=1\n"); return 2; } } if(getenv("Q4E_QSA_TOP")) QSA_TOP=atoi(getenv("Q4E_QSA_TOP")); QSA_CHK=getenv("Q4E_QSACHK")!=0; V2_OFF=getenv("Q4E_NOV2")!=0; OLDATT=getenv("Q4E_OLDATT")!=0; PERTOK=getenv("Q4E_PERTOK")!=0; if(getenv("Q4E_GNT")) GNT=atoi(getenv("Q4E_GNT")); if(getenv("Q4E_GRPW")) GRPW=atoi(getenv("Q4E_GRPW")); if(getenv("Q4E_GTH")) GTH=atoi(getenv("Q4E_GTH")); if(getenv("Q4E_GEMM_SWAP")) GEMM_SWAP=atoi(getenv("Q4E_GEMM_SWAP")); if(getenv("Q4E_BMAX")) BMAX=atoi(getenv("Q4E_BMAX")); NOK1=getenv("Q4E_NOK1")!=0; if(BMAX<16) BMAX=16; if(BMAX>1024) BMAX=1024; ATTCHK=getenv("Q4E_ATTCHK")!=0; if(OLDATT||ATTCHK){ fprintf(stderr,"Q4E_OLDATT / Q4E_ATTCHK need the f32 KV cache (f16 since step 32)\n"); return 2; } PFA_OLD=getenv("Q4E_PFA_OLD")!=0; DECATT_OLD=getenv("Q4E_DECATT_OLD")!=0; if(getenv("Q4E_SYNC_LAYERS")) SYNC_LAYERS=atoi(getenv("Q4E_SYNC_LAYERS")); PFACHK=getenv("Q4E_PFACHK")!=0; if(getenv("Q4E_PFA_WG")) PFA_WG=atoi(getenv("Q4E_PFA_WG")); if(getenv("Q4E_PFA_TKMAX")) PFA_TKMAX=atof(getenv("Q4E_PFA_TKMAX")); if(getenv("Q4E_PFACFG")) sscanf(getenv("Q4E_PFACFG"),"%d %d %*d %d",&PFA_NL,&PFA_NT,&PFA_NH); if(getenv("Q4E_ATT_NCH")) ATT_NCH=atoi(getenv("Q4E_ATT_NCH")); if(ATT_NCH<1||ATT_NCH>64) ATT_NCH=32; OVL_ON=getenv("Q4E_OVERLAP")!=0; PAIR_OFF=getenv("Q4E_PAIR")==0; GM2_OFF=getenv("Q4E_NOGM2")!=0; GD2_OFF=getenv("Q4E_NOGD2")!=0; if(getenv("Q4E_PMIN")) PMIN=atof(getenv("Q4E_PMIN"));   /* tok2 expert kernels: bit-identical but not faster (step 24), off by default */ if(getenv("Q4E_PGU_RPW")) P_GU_RPW=atoi(getenv("Q4E_PGU_RPW")); if(getenv("Q4E_PDN_RPW")) P_DN_RPW=atoi(getenv("Q4E_PDN_RPW")); if(getenv("Q4E_DN_RPW")) MOE_DN_RPW=atoi(getenv("Q4E_DN_RPW")); if(getenv("Q4E_DN_TH")) MOE_DN_TH=atoi(getenv("Q4E_DN_TH"));
  { const char*e=getenv("Q4E_DENSE6"); const TI*r6=0; for(int i=0;i<NT&&!r6;i++) if(!strncmp(TS[i].name,"blk.0.",6)&&(strstr(TS[i].name,"attn_qkv_gate.weight")||strstr(TS[i].name,"attn_q.weight"))) r6=&TS[i];
    /* default: on when the file's own dense weights are <= 6 bits (IQ2_XS file: Q6_K / Q5_K), so 6 bits lose nothing the file had, or when its
     * experts are IQ types (IQ3_S file: the expert quantization dominates the error; full model decode KLD vs exact 0.0567 -> 0.0573, +6 % decode).
     * Off for Q4_K_M (KLD 0.008 -> 0.016, RESULTS.md step C).  Q4E_DENSE6=0/1 forces */
    const TI*g6=0; for(int i=0;i<NT&&!g6;i++) if(!strncmp(TS[i].name,"blk.0.",6)&&strstr(TS[i].name,"ffn_gate_exps.weight")) g6=&TS[i];
    DENSE6=e?strcmp(e,"0")!=0:((r6&&(r6->type==14||r6->type==13||r6->type==12||r6->type==2||r6->type==6))||(g6&&iq_is(g6->type))); }
  { char*e=getenv("Q4E_MEMFLOOR_GB"); if(e) MEMFLOOR_KB=(long)(atof(e)*1048576); double nl=1.4+0.52*NLAYERS; /* measured on Q4_K_M: 8 layers 4.85, 16 layers 8.87, 40 layers 21.6 GiB */ if(nl>21.8) nl=21.8; { double e=0,ref=19.082*NLAYERS/40*1073741824.0; /* Q4_K_M expert bytes; other files (IQ: q4x on the device) scale the estimate down */ for(int i=0;i<NT;i++){ const TI*t=&TS[i]; int L; if(sscanf(t->name,"blk.%d.",&L)!=1||L>=NLAYERS||!strstr(t->name,"_exps.")) continue; e+=iq_is(t->type)?(double)iq_dev_bytes(t->type,tbytes(t)):(double)tbytes(t); } printf("experts on the device: %.2f GiB (Q4_K_M %.2f)\n",e/1073741824.0,ref/1073741824.0); if(e<ref) nl-=0.8*(ref-e)/1073741824.0; /* IQ2_XS, ctx 12288: estimate 21.48 with the full difference, 21.81 used */ } double need=CAPBYTES/1073741824.0; if(nl<need) need=nl; if(DENSE6) need+=(npu_wanted()&&!(getenv("Q4E_DENSE6_NPU8")&&!strcmp(getenv("Q4E_DENSE6_NPU8"),"0"))?0.97:-0.30)*NLAYERS/40; /* 40 layers: q6_0p saves 0.30 GiB against Q8_0; with the NPU the Q8_0 copies add 1.27 */ if(MTP_ON) need+=0.95+(DVFILE?0.19:0); /* + draft lm_head copy, 86240 rows 0.17 GiB */ /* blk.40: Q8_0 experts 0.86 GiB + dense */ need+=(NLAYERS/4+MTP_ON)*(double)(MAXCTX-2048)*(1024*KVB+256)/1073741824.0; need+=(BMAX-64)*0.43/1024.0; need+=0.08; /* batch buffers about 0.4 MB per token */ /* QSA KV cache + rope table beyond the 2048 the measurements had */ double mg=getenv("Q4E_MARGIN_GB")?atof(getenv("Q4E_MARGIN_GB")):3.0; mem_guard_start(need,mg); } TEMB=tget("token_embd.weight"); PLE_TBL=tget("per_layer_token_embd.weight"); PLE_RB=(int)(tbytes(PLE_TBL)/PLE_TBL->dim[1]);
  if(getenv("Q4E_LOFF")) LOFF=atoi(getenv("Q4E_LOFF"));
  if(npu_wanted()&&!getenv("Q4E_DMABUF")) setenv("Q4E_DMABUF","1",1);   /* N2: every allocation exportable to the DSP */
  CHECK(kuInit(0)); CUdevice dev; CHECK(kuDeviceGet(&dev,0)); CUcontext ctx; CHECK(kuCtxCreate(&ctx,0,dev)); CHECK(kuModuleLoad(&MOD,argv[2])); npu_start();
  #define GF(var,name) CHECK(kuModuleGetFunction(&var,MOD,name))
  GF(F_q6,"q6_0p_gemv"); GF(F_q6v2,"q6_0p_gemv_v2"); GF(F_q6gemm,"q6_0p_gemm_i8");
  GF(F_norm,"hc_norm"); GF(F_gemv_tk,"q8_0p_gemv_tk"); GF(F_gate_mix,"hc_gate_mix"); GF(F_combine,"hc_combine"); GF(F_q8,"q8_0p_gemv"); GF(F_q8s2,"q8_0p_gemv_s2"); GF(F_gdn_pre,"gdn_pre"); GF(F_gdn_delta,"gdn_delta"); GF(F_gdn_post,"gdn_post");
  GF(F_qsa_prep,"qsa_prep"); GF(F_attn,"attention_decode_gqa"); GF(F_attp,"qsa_attn_part"); GF(F_attc,"qsa_attn_comb"); GF(F_attpf,"qsa_attn_pf"); GF(F_attpf1,"qsa_attn_pf1"); GF(F_qsa_gate,"qsa_gate"); GF(F_router,"gemv"); GF(F_topk,"router_topk"); GF(F_act,"moe_act"); GF(F_comb,"moe_combine"); GF(F_k4,"q4k_moe_gemv"); GF(F_k5,"q5k_moe_gemv"); GF(F_k6,"q6k_moe_gemv"); GF(F_d4,"q4k_moe_dn"); GF(F_argmax,"argmax"); GF(F_d5,"q5k_moe_dn"); GF(F_q8moe,"q8_0p_moe_gemv"); GF(F_pair,"moe_pair"); GF(F_gate_mix2,"hc_gate_mix2"); GF(F_gdn_delta2,"gdn_delta2"); GF(F_k4p,"q4k_moe_gemv2"); GF(F_k5p,"q5k_moe_gemv2"); GF(F_d5p,"q5k_moe_dn2"); GF(F_v2,"q8_0p_gemv_v2"); GF(F_quant,"q8_quant"); GF(F_bucket,"moe_bucket"); GF(F_mgu4,"moe_q4_gu_i8"); GF(F_mgu5,"moe_q5_gu_i8"); GF(F_mdn5,"moe_q5_dn_i8"); if(kuModuleGetFunction(&F_mdn4,MOD,"moe_q4_dn_i8")) F_mdn4=0; GF(F_mdn6,"moe_q6_dn_i8"); GF(F_mixout,"hc_mix_out"); GF(F_router_b,"router_b"); GF(F_gdn_pre_b,"gdn_pre_b"); GF(F_gdn_delta_b,"gdn_delta_b"); GF(F_gemm,"q8_0p_gemm_i8"); GF(F_gemm1,"q8_0p_gemm_k1"); GF(F_pleg,"ple_gate"); GF(F_plec,"ple_conv"); GF(F_idxg,"qsa_idx_gemm"); GF(F_idxgv,"qsa_idx_gemv"); GF(F_idxgt,"qsa_idx_gemm_t"); IDXG_OLD=getenv("Q4E_IDXG_OLD")!=0; GF(F_idxp,"qsa_idx_prep"); GF(F_idxl,"qsa_idx_pool"); GF(F_idxs,"qsa_idx_score"); GF(F_idxsel,"qsa_idx_select"); for(int t=0;t<32;t++){ const char*kn=iq_kname(t); if(kn&&kuModuleGetFunction(&F_iq[t],MOD,kn)) F_iq[t]=0; char gn[48]; if(kn){ snprintf(gn,sizeof gn,"%.*s_g",(int)(strlen(kn)-5),kn); if(kuModuleGetFunction(&F_iqg[t],MOD,gn)) F_iqg[t]=0; } } if(getenv("Q4E_IQ_WG")) IQ_WG=atoi(getenv("Q4E_IQ_WG")); if(getenv("Q4E_IQG_RPW")) IQG_RPW=atoi(getenv("Q4E_IQG_RPW")); if(getenv("Q4E_IQG_TH")) IQG_TH=atoi(getenv("Q4E_IQG_TH")); 
  RT=malloc((size_t)MAXCTX*64*4); for(int p=0;p<MAXCTX;p++) for(int i=0;i<32;i++){ double th=p*pow(1e7,-2.0*i/64); RT[p*64+2*i]=(float)cos(th); RT[p*64+2*i+1]=(float)sin(th); }
  bX=dalloc((size_t)BMAX*HC*E*4); bXN=dalloc((size_t)BMAX*HC*E*4); bLI=dalloc((size_t)BMAX*512*4); bMIX=dalloc((size_t)BMAX*E*4); bY=dalloc((size_t)BMAX*12400*4); bBO=dalloc((size_t)BMAX*E*4); bQ=dalloc((size_t)BMAX*4096*4); bATT=dalloc((size_t)BMAX*4096*4); dATTP=dalloc((size_t)64*2*8*260*4); dATTPB=dalloc((size_t)PFA_PMAX*16*260*4); bGATE=dalloc((size_t)BMAX*4096*4); bFIN=dalloc((size_t)BMAX*4096*4); bLG=dalloc((size_t)BMAX*272*4); bID=dalloc((size_t)BMAX*64); bW=dalloc((size_t)BMAX*64);
  bGU8=dalloc((size_t)BMAX*2*NUSED*FFE*4); bSGU=dalloc((size_t)BMAX*2*FFE*4); bHH=dalloc((size_t)BMAX*9*FFE*4); bY9=dalloc((size_t)BMAX*9*E*4); bFFN=dalloc((size_t)BMAX*E*4); dXQ=dalloc((size_t)BMAX*(8192/256*88)*4+256); bGT=dalloc((size_t)BMAX*8192*4); bLST=dalloc((size_t)(256+256*BMAX)*4); dXQ2=dalloc((size_t)BMAX*9*176*4+256); dPAD=dalloc(64); dXQD=dalloc((size_t)16*8*88*4); dIDXO=dalloc((size_t)BMAX*640*4); dIDXQ=dalloc((size_t)BMAX*512*4); dIDXS=dalloc((size_t)BMAX*8192*4); dPART=dalloc((248320/AM_PER+1)*16); dPART2=dalloc(2*(((248320/AM_PER+1)*16+255)&~255ul)); dLOG2=dalloc((size_t)2*248320*4); dITEMS=dalloc(256); dARG=dalloc(64); dLOG=dalloc(248320*4); dEMB=dalloc(2048*4); dKEY=dalloc(8192*4); dVAL=dalloc(2048*4); HOSTX=malloc((size_t)BMAX*HC*E*4); bind(0);
  { const TI*a[1]={tget("output.weight")}; w_lm=up_q8(a,1); }
  if(getenv("Q4E_LOOKUP")) LOOKUP=atoi(getenv("Q4E_LOOKUP")); if(getenv("Q4E_LK_NG")) LK_NG=atoi(getenv("Q4E_LK_NG")); if(getenv("Q4E_LK_OVR")) LK_OVR=atoi(getenv("Q4E_LK_OVR")); if(LK_NG<1) LK_NG=1;
  { if(DENSE6) printf("dense6: GDN in-projection, QSA qkv and out-projections requantized to 6 bits (q6_0p) at load\n");
    /* with the NPU on, prefill also keeps Q8_0 copies of those matrices (the DSP reads Q8_0 only): +1.36 GB, prefill speed of Q8_0 dense; Q4E_DENSE6_NPU8=0: none */
    DENSE6_NPU8=DENSE6&&NPU_ON&&!(getenv("Q4E_DENSE6_NPU8")&&!strcmp(getenv("Q4E_DENSE6_NPU8"),"0")); if(DENSE6_NPU8) printf("dense6: Q8_0 copies for the NPU prefill\n"); }
  { const char*e=getenv("Q4E_LM4"); LM4_ON=!e||strcmp(e,"0"); if((e=getenv("Q4E_LM4_D"))) LM4_D=atof(e); if((e=getenv("Q4E_LM4_E"))) LM4_E=atof(e); if((e=getenv("Q4E_LM4_DS"))) LM4_DS=atof(e); LM4_CHK=getenv("Q4E_LM4_CHECK")!=0;
    if((e=getenv("Q4E_LM4_CAP"))) LM4_CAP=atoi(e); if((e=getenv("Q4E_LM4_CAPS"))) LM4_CAPS=atoi(e); if(LM4_CAP<16) LM4_CAP=16; if(LM4_CAPS<16) LM4_CAPS=16; if(LM4_CAPS>16384) LM4_CAPS=16384;
    LM4_CAP=(LM4_CAP+3)&~3; LM4_CAPS=(LM4_CAPS+3)&~3; if(LM4_CAP>LM4_CAPS) LM4_CAPS=LM4_CAP;
    if(LM4_ON){ double l0=now(); lm4_build(tget("output.weight")); dLST=dalloc(2*LM4_LSTB); GF(F_q4h,"q4_0p_gemv"); GF(F_q4h2,"q4_0p_gemv_v2"); GF(F_q8i,"q8_0p_gemv_idx"); GF(F_lsel,"lm_select");
      atexit(lm4_report); printf("lm4: two-stage output layer on (error bound %.2f, greedy D %.2f capacity %d, sampling D %.2f + %.1f T capacity %d), 4-bit head built in %.2f s\n",LM4_E,LM4_D>0?LM4_D:2*LM4_E+0.5f,LM4_CAP,2*LM4_E,LM4_DS,LM4_CAPS,now()-l0); } } w_head_norm=up_f32(tget("output_hc_norm.weight")); w_head_dn=up_q8_1(tget("output_hc_down.weight")); w_head_up=up_q8_1(tget("output_hc_up.weight"));
  { TI*k=tgetf(PLE_LAYER,"ple_key.weight"),*v=tgetf(PLE_LAYER,"ple_value.weight"); PLE_WK=up_q8_1(k); PLE_WV=up_q8_1(v);
    #define HF(var,suffix,n) var=malloc((n)*4); memcpy(var,tdata(tgetf(PLE_LAYER,suffix)),(n)*4)
    HF(PLE_NK,"ple_norm_key.weight",8192); HF(PLE_NQ,"ple_norm_query.weight",8192); HF(PLE_NC,"ple_norm_conv.weight",8192);
    { const uint16_t*b=(const uint16_t*)tdata(tgetf(PLE_LAYER,"ple_conv1d.weight")); PLE_CW=malloc(8192*4*4); for(int i=0;i<8192*4;i++){ uint32_t u=(uint32_t)b[i]<<16; memcpy(&PLE_CW[i],&u,4); } }
    PLE_HIST=calloc(10*8192,4); ple_init(); }
  size_t exp_bytes=0; for(int L=0;L<NLAYERS;L++){ exp_bytes+=tbytes(tgetf(L,"ffn_gate_exps.weight"))*2+tbytes(tgetf(L,"ffn_down_exps.weight")); }
  stg_gu=dalloc((size_t)NUSED*tbytes(tgetf(0,"ffn_gate_exps.weight"))/NEXP*2+1); stg_dn=dalloc((size_t)NUSED*tbytes(tgetf(0,"ffn_down_exps.weight"))/NEXP+1);
  tmadvise(PLE_TBL,MADV_RANDOM); tmadvise(TEMB,MADV_RANDOM);
  pthread_t rat; RA_NL=NLAYERS; pthread_create(&rat,0,ra_thread,0);
  for(int L=0;L<NLAYERS;L++){ LOAD_AT=L; size_t need=tbytes(tgetf(L,"ffn_gate_exps.weight"))*2+tbytes(tgetf(L,"ffn_down_exps.weight")); int stream=L>=STREAM_FROM;
    /* automatic: stream the layer if keeping it would push past the cap, leaving room for the layers that remain dense-only */
    if(!stream&&STREAM_FROM==NLAY&&DEVBYTES+need+(size_t)(NLAYERS-L)*60000000ul>CAPBYTES) stream=1;
    load_layer(L,stream); conv_free(L); if(!stream) layer_io(L,1); if(L%8==7||L==NLAYERS-1) printf("loaded layer %d, device %.2f GiB, %.1f s\n",L,DEVBYTES/1073741824.0,now()-t0); fflush(stdout); }
  LOAD_AT=NLAYERS; pthread_join(rat,0);
  if(MTP_ON){ load_mtp(); if(DVFILE) load_draft_vocab(); printf("loaded MTP block (blk.%d), device %.2f GiB\n",ML,DEVBYTES/1073741824.0); }
  conv_free(-1); if(CV_S>0) printf("dense weights converted to Q8_0 at load: %.1f s\n",CV_S); if(IQ_LOAD_S>0) printf("IQ experts transcoded to q4x at load: %.1f s\n",IQ_LOAD_S);
  int nstream=0; for(int L=0;L<NLAYERS;L++) nstream+=LY[L].streamed; printf("streamed expert layers: %d of %d; device bytes %.2f GiB; load %.1f s\n",nstream,NLAYERS,DEVBYTES/1073741824.0,now()-t0); if(DENSE6) printf("dense6: requantization %.1f s, relative error energy vs the Q8_0 weights %.3e\n",Q6_LOAD_S,Q6_SS8>0?Q6_SSE/Q6_SS8:0);
  if((MTP_ON||KLDV2)&&nstream){ fprintf(stderr,"--mtp / --kld-v2 need every expert layer resident (raise --cap-gb or use fewer --layers)\n"); return 2; }
  if(SERVE){ int rc=serve_loop(); CHECK(kuCtxDestroy(ctx)); return rc; }
  if(NKLD){ if(NLAYERS!=NLAY) fprintf(stderr,"WARNING: kld with %d of %d layers is meaningless except as a smoke test\n",NLAYERS,NLAY); int nb0=NOBATCH; int*toks0=malloc(sizeof TOKS); memcpy(toks0,TOKS,sizeof TOKS);
    for(int f=0;f<NKLD;f++){ KPN[0]=KPN[3]=0; for(int pass=0;pass<4;pass++){ if(pass==1&&!KLDBOTH) continue; if(pass==2&&!getenv("Q4E_KLD_DENSE")) continue; if(pass==3&&!(getenv("Q4E_KLD_PAIR")&&NPU_ON)) continue;
      int qd0=QSA_DENSE,npu0=NPU_ON; if(KLDBOTH) NOBATCH=pass; if(KLDV2) NOBATCH=2; KP_CUR=pass==0||pass==3?pass:-1;
      if(pass==2){ NOBATCH=0; QSA_DENSE=1; printf("kld: extra pass with dense QSA attention (Q4E_KLD_DENSE=1), same process\n"); }
      if(pass==3){ NOBATCH=0; NPU_ON=0; printf("kld: extra prefill pass with the NPU off (Q4E_KLD_PAIR), same process\n"); }   /* A/B of the sparse selection */ K_nll=K_nllb=K_kld=K_pd2=K_maxpd=0; K_n=K_same=0; K_kldmax=0; memset(K_bk,0,sizeof K_bk); memset(K_bn,0,sizeof K_bn); memset(K_bs,0,sizeof K_bs); run_kld(KLDFILES[f],KLDCH); QSA_DENSE=qd0; NPU_ON=npu0; KP_CUR=-1; }
      if(KPN[3]) kld_pair_report(KLDFILES[f]); }
    memcpy(TOKS,toks0,sizeof TOKS); free(toks0);
    NOBATCH=nb0; KLD_ON=0; reset_state(); printf("mem guard: lowest MemAvailable during kld %.2f GiB\n",MEM_MIN_KB/1048576.0); if(!ntok&&!PROMPTS){ CHECK(kuCtxDestroy(ctx)); return 0; } }
  if(PROMPTS){ if(!MTP_ON){ fprintf(stderr,"--prompts needs --mtp\n"); return 2; } run_prompts(PROMPTS,gen); printf("mem guard: lowest MemAvailable during run %.2f GiB\n",MEM_MIN_KB/1048576.0); CHECK(kuCtxDestroy(ctx)); return 0; }
  if(CHECKDIR){ REFL=calloc(NLAY,sizeof(float*)); for(int L=0;L<NLAYERS;L++){ char n[64]; snprintf(n,sizeof n,"hc_combine-%d.0.f32",L); REFL[L]=rdfile(CHECKDIR,n,0); } }
  float *ref_lg=CHECKDIR?rdfile(CHECKDIR,"result_output.0.f32",0):0;
  if(ntok+gen+4>MAXCTX){ fprintf(stderr,"prompt of %d tokens + %d does not fit --ctx %d\n",ntok,gen,MAXCTX); return 2; }
  int cur=-1; double tg=0; int nprompt=ntok; NPROMPT=ntok; float*HPR=MTP_ON?malloc((size_t)(ntok+1)*HC*E*4):0; float*lg=0; double tp0=now();
  int anystream=0; for(int L=0;L<NLAYERS;L++) anystream|=LY[L].streamed;
  if(!NOBATCH&&!anystream){ for(int t=0;t<nprompt;){ int B=nprompt-t<BMAX?nprompt-t:BMAX; int last=(t+B==nprompt); cur=step_batch(t,B,last,&lg); if(MTP_ON){ CHECK(kuCtxSynchronize()); CHECK(kuMemcpyDtoH(HPR+(size_t)t*HC*E,bX,(size_t)B*HC*E*4)); }
      if(CHECKDIR&&lg&&ref_lg&&last){ double md=0,mr=0; int br=0; for(int i=0;i<248320;i++){ double d=fabs(lg[i]-ref_lg[i]); if(d>md)md=d; if(fabs(ref_lg[i])>mr)mr=fabs(ref_lg[i]); if(ref_lg[i]>ref_lg[br]) br=i; } printf("tok %2d logits: max|d| %.3e (max %.3e) top1 ours %d llama.cpp %d\n",t+B-1,md,mr,cur,br); }
      t+=B; } }
  else
  for(int t=0;t<nprompt;t++){ double s=now(); int last=(t==nprompt-1); cur=step(t,last,t,&lg); (void)s; if(MTP_ON){ CHECK(kuCtxSynchronize()); CHECK(kuMemcpyDtoH(HPR+(size_t)t*HC*E,bX,(size_t)HC*E*4)); }
    if(CHECKDIR&&lg&&ref_lg&&last){ double md=0,mr=0; int ba=0,br=0; const float*r=ref_lg; for(int i=0;i<248320;i++){ double d=fabs(lg[i]-r[i]); if(d>md)md=d; if(fabs(r[i])>mr)mr=fabs(r[i]); if(r[i]>r[br]) br=i; } printf("tok %2d logits: max|d| %.3e (max %.3e) top1 ours %d llama.cpp %d\n",t,md,mr,cur,br); (void)ba; } }
  { double tp=now()-tp0; printf("prefill %d tokens %.3f s = %.2f tok/s (expert streaming %.3f s)\n",nprompt,tp,nprompt/tp,T_STREAM); }
  printf("prompt done, next token %d\n",cur); int pos=nprompt; T_STREAM=0; memset(HT,0,sizeof HT);
  { GenStat st; tg=gen_tokens(cur,nprompt,HPR,gen,MTP_ON,0,&st); if(MTP_ON) pos=st.pos; else pos+=gen; if(MTP_ON) gen=st.n; }
  if(BBENCH) run_bbench(pos);
  if(KBENCH){ run_kbench(KBENCH-1); }
  if(OVL_ON){ long t=0,w=0; for(int i=0;i<9;i++){ t+=OVL_HIST[i]; w+=i*OVL_HIST[i]; } printf("expert overlap of the two verify tokens per layer (shared of 8):"); for(int i=0;i<9;i++) printf(" %d:%ld",i,OVL_HIST[i]); printf(" | mean %.2f\n",t?(double)w/t:0); }
  printf("mem guard: lowest MemAvailable during run %.2f GiB\n",MEM_MIN_KB/1048576.0);
  if(gen&&HT[5]>0) printf("host per step (ms): ple sync wait %.2f, ple host %.2f, final sync wait %.2f, logits readback %.2f, argmax %.2f\n",HT[0]/HT[5]*1e3,HT[1]/HT[5]*1e3,HT[2]/HT[5]*1e3,HT[3]/HT[5]*1e3,HT[4]/HT[5]*1e3);
  if(gen) printf("decode %.2f tok/s (%d tokens, %.3f s; expert streaming %.3f s)\n",gen/tg,gen,tg,T_STREAM);
  CHECK(kuCtxDestroy(ctx)); return 0; }
