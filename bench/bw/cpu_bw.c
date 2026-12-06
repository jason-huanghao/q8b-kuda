// cpu_bw: CPU memory bandwidth (read-sum, memcpy) with N threads, optional core-set via taskset.
#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <pthread.h>
#include <stdint.h>
#include <time.h>
static double now(void){struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return t.tv_sec+t.tv_nsec*1e-9;}
typedef struct{uint8_t*a,*b;size_t n;int mode;uint64_t sink;pthread_barrier_t*bar;int reps;double t;}T;
static void*run(void*p){T*t=p;
  for(int r=-1;r<t->reps;r++){
    pthread_barrier_wait(t->bar);
    if(t->mode==0){ uint64_t s=0; const uint64_t*x=(const uint64_t*)t->a; size_t m=t->n/8; uint64_t s1=0,s2=0,s3=0;
      for(size_t i=0;i+4<=m;i+=4){s+=x[i];s1+=x[i+1];s2+=x[i+2];s3+=x[i+3];} t->sink+=s+s1+s2+s3; }
    else memcpy(t->b,t->a,t->n);
    pthread_barrier_wait(t->bar);
  } return 0;}
int main(int argc,char**argv){
  int nt=argc>1?atoi(argv[1]):1; size_t mb=argc>2?atoi(argv[2]):512; int reps=5;
  size_t per=(mb<<20)/nt;
  printf("# threads=%d total_MB=%zu\n#mode GBps(best of %d) GBps(median)\n",nt,mb,reps);
  for(int mode=0;mode<2;mode++){
    pthread_barrier_t bar; pthread_barrier_init(&bar,0,nt+1);
    T*ts=calloc(nt,sizeof*ts); pthread_t*th=malloc(nt*sizeof*th);
    for(int i=0;i<nt;i++){ts[i].a=aligned_alloc(4096,per);ts[i].b=aligned_alloc(4096,per);memset(ts[i].a,i+1,per);memset(ts[i].b,0,per);ts[i].n=per;ts[i].mode=mode;ts[i].bar=&bar;ts[i].reps=reps;pthread_create(&th[i],0,run,&ts[i]);}
    double rates[16];int nr=0;
    for(int r=-1;r<reps;r++){pthread_barrier_wait(&bar);double t0=now();pthread_barrier_wait(&bar);double dt=now()-t0; if(r>=0){double bytes=(double)per*nt*(mode?2:1);rates[nr++]=bytes/dt/1e9;}}
    for(int i=0;i<nt;i++)pthread_join(th[i],0);
    for(int i=0;i<nr;i++)for(int j=i+1;j<nr;j++)if(rates[j]<rates[i]){double t=rates[i];rates[i]=rates[j];rates[j]=t;}
    printf("%s %.2f %.2f\n",mode?"memcpy(r+w)":"read_sum",rates[nr-1],rates[nr/2]);
    for(int i=0;i<nt;i++){free(ts[i].a);free(ts[i].b);}
  } return 0;}
