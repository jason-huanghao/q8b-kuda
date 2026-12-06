// ewok_stats: dump ir3 variant stats of every kernel in an ops.q8b (EwokOS toolchain output)
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <adreno/adreno_prog.h>
#include "q8b_kuda_image.h"
int main(int argc,char**argv){
  FILE*f=fopen(argv[1],"rb"); if(!f){perror(argv[1]);return 1;}
  fseek(f,0,SEEK_END); long n=ftell(f); rewind(f); uint8_t*b=malloc(n); if(fread(b,1,n,f)!=(size_t)n)return 1;
  struct q8b_kuda_header*h=(void*)b; struct q8b_kuda_record*r=(void*)(b+sizeof*h);
  printf("kernel,instr64,instrlen,constlen,shared_B,max_reg,max_half_reg,double_thr,mergedregs,branchstack,pvtmem,local\n");
  for(uint32_t i=0;i<h->kernel_count;i++){
    adreno_prog_blob_t*bl=(void*)(b+r[i].blob_offset); adreno_prog_kernel_t*k=&bl->kern[0];
    printf("%s,%u,%u,%u,%u,%u,%u,%u,%u,%u,%u,%u\n",r[i].name,k->binary_words/2,k->instrlen,k->constlen,k->shared_size,
      k->max_reg+1,k->max_half_reg+1,k->double_threadsize,k->mergedregs,k->branchstack_hw,k->pvtmem_size,
      r[i].local_size[0]*r[i].local_size[1]*r[i].local_size[2]);
  } return 0;}
