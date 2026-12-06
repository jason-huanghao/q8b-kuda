/* vk_vec_add: first Phase-4.3 exit test - KUDA API -> Vulkan backend, vec_add with pointer offsets (adapted from the author's q8b test). */
#include <kuda.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#define CHECK(c) do{ CUresult r_=(c); if(r_){ const char*s_=0; kuGetErrorString(r_,&s_); fprintf(stderr,"%s:%d %s (%d)\n",__FILE__,__LINE__,s_?s_:"err",r_); return 1; } }while(0)
static int run(CUmodule mod, unsigned offset){
  const unsigned n=1027; size_t bytes=(n+17)*4; CUdeviceptr da,db,dc;
  CHECK(kuMemAlloc(&da,bytes)); CHECK(kuMemAlloc(&db,bytes)); CHECK(kuMemAlloc(&dc,bytes));
  float*a=malloc(bytes),*b=malloc(bytes),*o=malloc(bytes);
  for(unsigned i=0;i<n+17;i++){a[i]=i*0.25f;b[i]=(int)(n-i)*0.5f;}
  memset(o,0xa5,bytes);
  CHECK(kuMemcpyHtoD(da,a,bytes)); CHECK(kuMemcpyHtoD(db,b,bytes)); CHECK(kuMemcpyHtoD(dc,o,bytes));
  da+=offset; db+=offset; dc+=offset;
  CUfunction fn; CHECK(kuModuleGetFunction(&fn,mod,"vec_add"));
  int count=n; void*args[]={&da,&db,&dc,&count};
  CHECK(kuLaunchKernel(fn,(n+255)/256,1,1,256,1,1,0,NULL,args,NULL));
  CHECK(kuCtxSynchronize()); CHECK(kuMemcpyDtoH(o,dc,n*4));
  unsigned io=offset/4, bad=n;
  for(unsigned i=0;i<n;i++) if(o[i]!=a[i+io]+b[i+io]){bad=i;break;}
  if(bad!=n){printf("FAIL offset=%u mismatch[%u] got=%f exp=%f\n",offset,bad,o[bad],a[bad+io]+b[bad+io]);return 1;}
  printf("PASS vec_add offset=%u: %u values OK\n",offset,n);
  CHECK(kuMemFree(da-offset)); CHECK(kuMemFree(db-offset)); CHECK(kuMemFree(dc-offset)); free(a);free(b);free(o); return 0;
}
int main(int argc,char**argv){
  CHECK(kuInit(0)); CUdevice dev; CHECK(kuDeviceGet(&dev,0)); char nm[128]; CHECK(kuDeviceGetName(nm,sizeof nm,dev)); printf("device: %s\n",nm);
  CUcontext ctx; CHECK(kuCtxCreate(&ctx,0,dev)); CUmodule mod; CHECK(kuModuleLoad(&mod,argv[1]));
  int rc=0; rc|=run(mod,0); rc|=run(mod,4); rc|=run(mod,16); rc|=run(mod,64);
  CHECK(kuModuleUnload(mod)); CHECK(kuCtxDestroy(ctx)); return rc; }
