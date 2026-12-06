// q8b_dump: dump the KUDA record table of an ops.q8b as JSON (authoritative param/pointer/scalar mapping)
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include "q8b_kuda_image.h"
int main(int argc,char**argv){
  FILE*f=fopen(argv[1],"rb"); if(!f){perror(argv[1]);return 1;}
  fseek(f,0,SEEK_END); long n=ftell(f); rewind(f); uint8_t*b=malloc(n); if(fread(b,1,n,f)!=(size_t)n)return 1;
  struct q8b_kuda_header*h=(void*)b; struct q8b_kuda_record*r=(void*)(b+sizeof*h);
  printf("[\n");
  for(uint32_t i=0;i<h->kernel_count;i++){ struct q8b_kuda_record*k=&r[i];
    printf(" {\"name\":\"%s\",\"local\":[%u,%u,%u],\"shared\":%u,\"param_total\":%u,\"rows_per_group\":%u,\"null_mask\":%d,\n  \"params\":[",
      k->name,k->local_size[0],k->local_size[1],k->local_size[2],k->shared_size,k->param_total,k->rows_per_group,k->null_mask_present?1:0);
    for(unsigned p=0;p<k->nparams;p++) printf("%s{\"o\":%u,\"off\":%u,\"size\":%u,\"flags\":%u}",p?",":"",k->params[p].ordinal,k->params[p].offset,k->params[p].size,k->params[p].flags);
    printf("],\n  \"pointers\":[");
    for(unsigned p=0;p<k->pointer_count;p++) printf("%s%u",p?",":"",k->pointer_ordinals[p]);
    printf("],\n  \"scalars\":{");
    for(unsigned p=0;p<k->scalar_count;p++) printf("%s\"%u\":%u",p?",":"",k->scalars[p].ordinal,k->scalars[p].uniform_dword);
    printf("}}%s\n",i+1<h->kernel_count?",":"");
  } printf("]\n"); return 0;}
