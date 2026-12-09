/* q4e --serve: one resident model that answers generation requests on stdin/stdout (used by moe/server/q4server.py).  Included by q4e.c.
 *
 * requests (one line each)
 *   GEN max_new temp top_k top_p seed mark n id_1 .. id_n     mark = end of the system prefix (0 = none), kept as a restore point
 *   STOP      end the running generation        QUIT      exit
 * replies
 *   READY ctx mtp     |  C cached total  (prompt tokens reused)  |  P done total  (prefill progress)  |  T id  (one generated token)
 *   D reason generated cached prefill_seconds generate_seconds drafts accepted        reason = eos | length | stop
 *   E message
 * All other engine output goes to stderr.
 *
 * Prompt reuse.  The GDN layers hold a recurrent state that cannot be rolled back, so reuse is only possible from a point whose state we still
 * have: the live state (everything processed so far), or one of two snapshots (end of the system prefix; the last prompt except its final token).
 * A snapshot holds the GDN and conv state, the PLE history and the last residual (for the MTP block).  The attention KV caches and the QSA index
 * caches are indexed by position, so they need no copy; a snapshot beyond the point where a request diverges is dropped because those cells are overwritten. */
#include <errno.h>
#include <poll.h>
static FILE*PROTO;
static void serve_redirect(void){ fflush(stdout); PROTO=fdopen(dup(1),"w"); dup2(2,1); }
#define REPLY(...) do{ fprintf(PROTO,__VA_ARGS__); fflush(PROTO); }while(0)
/* line reader on fd 0 that can also be polled without blocking */
static char*IN; static size_t IN_LEN,IN_CAP; static int IN_EOF;
static void in_fill(int wait_ms){ struct pollfd p={0,POLLIN,0}; if(IN_EOF||poll(&p,1,wait_ms)<=0) return;
  if(IN_CAP-IN_LEN<65536){ IN_CAP=IN_CAP*2+131072; IN=realloc(IN,IN_CAP); }
  ssize_t r=read(0,IN+IN_LEN,IN_CAP-IN_LEN-1); if(r>0) IN_LEN+=r; else if(r==0||(errno!=EINTR&&errno!=EAGAIN)) IN_EOF=1; }
static char*in_line(int block){ for(;;){ char*nl=IN_LEN?memchr(IN,'\n',IN_LEN):0;
    if(nl){ size_t n=nl-IN; char*l=malloc(n+1); memcpy(l,IN,n); l[n]=0; memmove(IN,nl+1,IN_LEN-n-1); IN_LEN-=n+1; return l; }
    if(IN_EOF) return 0; size_t before=IN_LEN; in_fill(block?-1:0); if(!block&&IN_LEN==before) return 0; } }
static int stop_requested(void){ char*l=in_line(0); if(!l) return IN_EOF; int s=!strcmp(l,"STOP")||!strcmp(l,"QUIT"); free(l); return s; }
/* ---- state ---- */
static int LIVE_N;                       /* positions 0..LIVE_N-1 of TOKS are in the model state */
static float LIVE_H[HC*E];               /* residual of position LIVE_N-1 */
typedef struct { int n; int*tok; float*st,*cv,*ple,*h; } Snap;
static Snap SNAP[2];                     /* 0: system prefix, 1: last prompt minus its final token */
static int ngdn(void){ int n=0; for(int L=0;L<NLAYERS;L++) n+=LY[L].gdn; return n; }
static void snap_take(Snap*s,int n,const float*h){
  if(!s->st){ int g=ngdn(); s->st=malloc((size_t)g*ST_N*4); s->cv=malloc((size_t)g*CV_N*4); s->ple=malloc((size_t)10*8192*4); s->h=malloc((size_t)HC*E*4); s->tok=malloc((size_t)MAXCTX*4); }
  CHECK(kuCtxSynchronize());
  for(int L=0,g=0;L<NLAYERS;L++){ if(!LY[L].gdn) continue; CHECK(kuMemcpyDtoH(s->st+(size_t)g*ST_N,LY[L].state+(size_t)LY[L].cur*ST_N*4,ST_N*4)); CHECK(kuMemcpyDtoH(s->cv+(size_t)g*CV_N,LY[L].conv_state+(size_t)LY[L].cur*CV_N*4,CV_N*4)); g++; }
  ple_hist_save(s->ple,n); memcpy(s->h,h,(size_t)HC*E*4); memcpy(s->tok,TOKS,(size_t)n*4); s->n=n; }
static void snap_restore(const Snap*s){
  CHECK(kuCtxSynchronize());
  for(int L=0,g=0;L<NLAYERS;L++){ if(!LY[L].gdn) continue; LY[L].cur=0; CHECK(kuMemcpyHtoD(LY[L].state,s->st+(size_t)g*ST_N,ST_N*4)); CHECK(kuMemcpyHtoD(LY[L].conv_state,s->cv+(size_t)g*CV_N,CV_N*4)); g++; }
  ple_hist_load(s->ple,s->n); memcpy(LIVE_H,s->h,(size_t)HC*E*4); LIVE_N=s->n; }
static int is_prefix(const int*a,int n,const int*b,int nb){ return n>0&&n<nb&&!memcmp(a,b,(size_t)n*4); }   /* n < nb: at least one token is left to run */
/* ---- prefill ---- */
/* positions [from, to) in batches; residuals feed the MTP block's KV cells.  Returns 0 if a STOP arrived. */
static int run_span(int from,int to,int total,float*HPR){
  int streamed=0; for(int L=0;L<NLAYERS;L++) streamed|=LY[L].streamed;
  for(int t=from;t<to;){ int B=to-t<BMAX?to-t:BMAX;
    if(streamed){ B=1; step(t,0,t,0); CHECK(kuCtxSynchronize()); CHECK(kuMemcpyDtoH(HPR,bX,(size_t)HC*E*4)); }
    else { step_batch(t,B,0,0); CHECK(kuCtxSynchronize()); CHECK(kuMemcpyDtoH(HPR,bX,(size_t)B*HC*E*4)); }
    if(MTP_ON){ mtp_catchup_b(t,t+B,HPR,t?LIVE_H:0); CHECK(kuCtxSynchronize()); }
    memcpy(LIVE_H,HPR+(size_t)(B-1)*HC*E,(size_t)HC*E*4); t+=B; LIVE_N=t; REPLY("P %d %d\n",t,total);
    if(stop_requested()) return 0; }
  return 1; }
/* ---- one request ---- */
static int is_eos(int id){ return id==248046||id==248044; }
static void serve_gen(char*line){
  char*p=line+4; long max_new=strtol(p,&p,10); SMP.temp=strtof(p,&p); SMP.topk=(int)strtol(p,&p,10); SMP.topp=strtof(p,&p); uint64_t seed=strtoull(p,&p,10); int mark=(int)strtol(p,&p,10), n=(int)strtol(p,&p,10);
  if(n<1||n+8>MAXCTX){ REPLY("E prompt of %d tokens does not fit the context of %d\n",n,MAXCTX); return; }
  static int*q; if(!q) q=malloc((size_t)(CTX_LIMIT+16)*4);
  for(int i=0;i<n;i++){ char*e; long v=strtol(p,&e,10); if(e==p||v<0||v>=248320){ REPLY("E bad token list\n"); return; } q[i]=(int)v; p=e; }
  SMP.rng=(seed+1)*0x9E3779B97F4A7C15ull|1;
  /* where can we start? */
  int from=0,use=-1;
  if(is_prefix(TOKS,LIVE_N,q,n)) from=LIVE_N;
  for(int i=0;i<2;i++) if(SNAP[i].n>from&&is_prefix(SNAP[i].tok,SNAP[i].n,q,n)){ from=SNAP[i].n; use=i; }
  if(use>=0) snap_restore(&SNAP[use]); else if(!from){ reset_state(); LIVE_N=0; }
  for(int i=0;i<2;i++) if(SNAP[i].n>from) SNAP[i].n=0;
  const int cached=from; memcpy(TOKS,q,(size_t)n*4); REPLY("C %d %d\n",cached,n);
  static float*HPR; if(!HPR) HPR=malloc((size_t)BMAX*HC*E*4);
  double t0=now();
  if(mark>from&&mark<n-1){ if(!run_span(from,mark,n,HPR)) goto stopped_early; snap_take(&SNAP[0],mark,LIVE_H); from=mark; }
  if(from<n-1&&!run_span(from,n-1,n,HPR)) goto stopped_early;
  if(n>1&&SNAP[1].n!=n-1) snap_take(&SNAP[1],n-1,LIVE_H);
  /* the last prompt token takes the decode path and yields the first generated token */
  if(MTP_ON) mtp_step(TOKS[n-1],n>1?LIVE_H:0,n-1,0);
  int cur=step(n-1,1,n-1,0); CHECK(kuMemcpyDtoH(LIVE_H,bX,(size_t)HC*E*4)); LIVE_N=n;
  double tp=now()-t0,s0=now(); long ng=0,ndr=0,nac=0; const char*why=0; int pos=n-1;   /* pos = last position in the state */
#define EMIT(id) do{ int id_=(id); if(is_eos(id_)) why="eos"; else { REPLY("T %d\n",id_); if(++ng>=max_new) why="length"; } }while(0)
  EMIT(cur);
  static float*h2; if(!h2) h2=malloc((size_t)2*HC*E*4);
  while(!why){
    if(stop_requested()){ why="stop"; break; }
    if(pos+4>=MAXCTX){ why="length"; break; }
    if(!MTP_ON){ TOKS[pos+1]=cur; cur=step(pos+1,1,pos+1,0); CHECK(kuMemcpyDtoH(LIVE_H,bX,(size_t)HC*E*4)); pos++; EMIT(cur); continue; }
    int d=mtp_step(cur,LIVE_H,pos+1,1); float pd=MTP_P; TOKS[pos+1]=cur; ndr++; int lk=0;
    if(LOOKUP){ int ml=0, L=lookup_draft(TOKS,pos+2,&ml); if(L>=0&&(pd<PMIN||(LK_OVR>0&&ml>=LK_OVR&&L!=d))){ lk=1; d=L; } }   /* prompt-lookup draft (q4e.c) */
    if(pd<PMIN&&!lk){ cur=step(pos+1,1,pos+1,0); CHECK(kuMemcpyDtoH(LIVE_H,bX,(size_t)HC*E*4)); pos++; EMIT(cur); continue; }
    TOKS[pos+2]=d; int yv[2]; step2(pos+1,pos+1,yv); CHECK(kuMemcpyDtoH(h2,bX,(size_t)2*HC*E*4));
    if(yv[0]==d){ nac++; mtp_step(d,h2,pos+2,0); pos+=2; cur=yv[1]; memcpy(LIVE_H,h2+HC*E,(size_t)HC*E*4); EMIT(d); if(!why) EMIT(cur); }
    else { for(int L=0;L<NLAYERS;L++) if(LY[L].gdn) LY[L].cur^=1; pos+=1; cur=yv[0]; memcpy(LIVE_H,h2,(size_t)HC*E*4); EMIT(cur); } }
#undef EMIT
  LIVE_N=pos+1; CHECK(kuCtxSynchronize());
  REPLY("D %s %ld %d %.3f %.3f %ld %ld\n",why,ng,cached,tp,now()-s0,ndr,nac); return;
stopped_early:
  REPLY("D stop 0 %d %.3f 0 0 0\n",cached,now()-t0); }
static int serve_loop(void){
  if(MTP_ON&&LY[ML].gdn){ fprintf(stderr,"serve: recurrent MTP block not supported\n"); return 2; }
  REPLY("READY %d %d\n",MAXCTX,MTP_ON);
  for(;;){ char*l=in_line(1); if(!l) break; if(!strncmp(l,"GEN ",4)) serve_gen(l); else if(!strcmp(l,"QUIT")){ free(l); break; } else if(strcmp(l,"STOP")) REPLY("E unknown command\n"); free(l); }
  return 0; }
