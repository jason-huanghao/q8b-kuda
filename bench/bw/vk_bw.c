// vk_bw: Vulkan compute memory-bandwidth microbenchmark (read+sum, copy).
// usage: vk_bw <device-name-substring> <memtype-mode: hv|dl> [groups]
#define _GNU_SOURCE
#include <vulkan/vulkan.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <math.h>
#include <stdint.h>
#define CK(x) do{VkResult r_=(x); if(r_){fprintf(stderr,"%s:%d %s = %d\n",__FILE__,__LINE__,#x,r_);exit(1);}}while(0)
static double now(void){struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return t.tv_sec+t.tv_nsec*1e-9;}
static uint32_t *load(const char*p,size_t*n){FILE*f=fopen(p,"rb");if(!f){perror(p);exit(1);}fseek(f,0,SEEK_END);*n=ftell(f);rewind(f);uint32_t*b=malloc(*n);fread(b,1,*n,f);fclose(f);return b;}
static VkPhysicalDevice pd; static VkDevice dev; static VkPhysicalDeviceMemoryProperties mp;
static uint32_t pick_mem(uint32_t bits, VkMemoryPropertyFlags want){
  for(uint32_t i=0;i<mp.memoryTypeCount;i++) if((bits&(1u<<i)) && (mp.memoryTypes[i].propertyFlags&want)==want) return i;
  fprintf(stderr,"no memtype for flags %x\n",want); exit(1);}
typedef struct{VkDeviceAddress addr;VkBuffer b;VkDeviceMemory m;void*p;size_t sz;uint32_t type;}Buf;
static Buf mkbuf(size_t sz, VkMemoryPropertyFlags want){
  Buf B={0}; B.sz=sz;
  VkBufferCreateInfo bi={VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,0,0,sz,VK_BUFFER_USAGE_STORAGE_BUFFER_BIT|VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,VK_SHARING_MODE_EXCLUSIVE};
  CK(vkCreateBuffer(dev,&bi,0,&B.b));
  VkMemoryRequirements mr; vkGetBufferMemoryRequirements(dev,B.b,&mr);
  B.type=pick_mem(mr.memoryTypeBits,want);
  VkMemoryAllocateFlagsInfo fl={VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO,0,VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT};
  VkMemoryAllocateInfo ai={VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,&fl,mr.size,B.type};
  CK(vkAllocateMemory(dev,&ai,0,&B.m)); CK(vkBindBufferMemory(dev,B.b,B.m,0));
  {VkBufferDeviceAddressInfo da={VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO,0,B.b};B.addr=vkGetBufferDeviceAddress(dev,&da);}
  if(mp.memoryTypes[B.type].propertyFlags&VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) CK(vkMapMemory(dev,B.m,0,VK_WHOLE_SIZE,0,&B.p));
  return B;}
int main(int argc,char**argv){
  const char*want=argc>1?argv[1]:"Turnip"; const char*mode=argc>2?argv[2]:"hv"; uint32_t groups=argc>3?atoi(argv[3]):4096;
  VkApplicationInfo ai={VK_STRUCTURE_TYPE_APPLICATION_INFO,0,"vk_bw",1,"none",1,VK_API_VERSION_1_2};
  VkInstanceCreateInfo ici={VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,0,0,&ai};
  VkInstance inst; CK(vkCreateInstance(&ici,0,&inst));
  uint32_t n=0; vkEnumeratePhysicalDevices(inst,&n,0); VkPhysicalDevice*pds=malloc(n*sizeof*pds); vkEnumeratePhysicalDevices(inst,&n,pds);
  pd=0; for(uint32_t i=0;i<n;i++){VkPhysicalDeviceProperties pr;vkGetPhysicalDeviceProperties(pds[i],&pr);if(strstr(pr.deviceName,want)){pd=pds[i];printf("# device: %s\n",pr.deviceName);break;}}
  if(!pd){fprintf(stderr,"device %s not found\n",want);return 1;}
  vkGetPhysicalDeviceMemoryProperties(pd,&mp);
  for(uint32_t i=0;i<mp.memoryTypeCount;i++) printf("# memtype %u flags=0x%x heap=%u\n",i,mp.memoryTypes[i].propertyFlags,mp.memoryTypes[i].heapIndex);
  uint32_t qn=0; vkGetPhysicalDeviceQueueFamilyProperties(pd,&qn,0); VkQueueFamilyProperties*qp=malloc(qn*sizeof*qp); vkGetPhysicalDeviceQueueFamilyProperties(pd,&qn,qp);
  uint32_t qf=0; for(uint32_t i=0;i<qn;i++) if(qp[i].queueFlags&VK_QUEUE_COMPUTE_BIT){qf=i;break;}
  float pr=1; VkDeviceQueueCreateInfo qi={VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,0,0,qf,1,&pr};
  VkPhysicalDeviceBufferDeviceAddressFeatures bda={VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES,0,VK_TRUE};
  VkDeviceCreateInfo di={VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,&bda,0,1,&qi}; CK(vkCreateDevice(pd,&di,0,&dev));
  VkQueue q; vkGetDeviceQueue(dev,qf,0,&q);
  VkMemoryPropertyFlags want_f = !strcmp(mode,"dl") ? VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT : (VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT|VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
  // pipelines
  const char*sh[2]={"shaders/read_sum.spv","shaders/copy.spv"}; VkPipeline pipe[2];
  VkPushConstantRange pcr={VK_SHADER_STAGE_COMPUTE_BIT,0,24};
  VkPipelineLayoutCreateInfo pli={VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,0,0,0,0,1,&pcr}; VkPipelineLayout pl; CK(vkCreatePipelineLayout(dev,&pli,0,&pl));
  for(int k=0;k<2;k++){size_t sz;uint32_t*code=load(sh[k],&sz);
    VkShaderModuleCreateInfo si={VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,0,0,sz,code};VkShaderModule sm;CK(vkCreateShaderModule(dev,&si,0,&sm));
    VkComputePipelineCreateInfo ci={VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,0,0,{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,0,0,VK_SHADER_STAGE_COMPUTE_BIT,sm,"main"},pl};
    CK(vkCreateComputePipelines(dev,0,1,&ci,0,&pipe[k]));}
  VkCommandPoolCreateInfo cpi={VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,0,0,qf}; VkCommandPool cp; CK(vkCreateCommandPool(dev,&cpi,0,&cp));
  VkFenceCreateInfo fi={VK_STRUCTURE_TYPE_FENCE_CREATE_INFO}; VkFence fence; CK(vkCreateFence(dev,&fi,0,&fence));
  size_t sizes_mb[]={4,16,64,256,1024};
  printf("# mode=%s groups=%u\n#kernel size_MB reps best_GBps median_GBps\n",mode,groups);
  for(int si=0;si<5;si++){ size_t sz=sizes_mb[si]<<20;
    Buf A=mkbuf(sz,want_f); size_t osz=(size_t)groups*256*16; if(osz<sz)osz=sz; if(osz<(32u<<20))osz=(32u<<20); Buf O=mkbuf(osz,want_f);  // O is also sz for copy; read_sum only writes first groups*256*4 B
    if(A.p){ memset(A.p,1,sz); if(O.p) memset(O.p,0,sz); }
    uint32_t nvec=(uint32_t)(sz/16);
    for(int k=0;k<2;k++){
      double bytes = k==0 ? (double)sz : 2.0*sz; // copy: read+write
      uint32_t reps=1; double best=0; double rates[7]; int nr=0;
      for(int pass=0;pass<8;pass++){
        VkCommandBufferAllocateInfo cai={VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,0,cp,VK_COMMAND_BUFFER_LEVEL_PRIMARY,1}; VkCommandBuffer cb; CK(vkAllocateCommandBuffers(dev,&cai,&cb));
        VkCommandBufferBeginInfo bgi={VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO}; CK(vkBeginCommandBuffer(cb,&bgi));
        vkCmdBindPipeline(cb,VK_PIPELINE_BIND_POINT_COMPUTE,pipe[k]);
        struct{uint64_t a,b;uint32_t n,pad;}pc={A.addr,O.addr,nvec,0};vkCmdPushConstants(cb,pl,VK_SHADER_STAGE_COMPUTE_BIT,0,24,&pc);
        VkMemoryBarrier mb={VK_STRUCTURE_TYPE_MEMORY_BARRIER,0,VK_ACCESS_SHADER_WRITE_BIT|VK_ACCESS_SHADER_READ_BIT,VK_ACCESS_SHADER_WRITE_BIT|VK_ACCESS_SHADER_READ_BIT};
        for(uint32_t r=0;r<reps;r++){vkCmdDispatch(cb,groups,1,1);vkCmdPipelineBarrier(cb,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,0,1,&mb,0,0,0,0);}
        CK(vkEndCommandBuffer(cb));
        VkSubmitInfo sub={VK_STRUCTURE_TYPE_SUBMIT_INFO,0,0,0,0,1,&cb};
        double t0=now(); CK(vkQueueSubmit(q,1,&sub,fence)); CK(vkWaitForFences(dev,1,&fence,1,~0ull)); double dt=now()-t0; vkResetFences(dev,1,&fence);
        vkFreeCommandBuffers(dev,cp,1,&cb);
        if(pass==0){ reps=(uint32_t)ceil(0.3/dt); if(reps<1)reps=1; continue; } // calibration/warm-up
        double rate=bytes*reps/dt/1e9; rates[nr++]=rate; if(rate>best)best=rate; if(nr==7)break;
      }
      // median
      for(int i=0;i<nr;i++)for(int j=i+1;j<nr;j++)if(rates[j]<rates[i]){double t=rates[i];rates[i]=rates[j];rates[j]=t;}
      printf("%s %zu %u %.2f %.2f\n",k?"copy(r+w)":"read_sum",sizes_mb[si],reps,best,rates[nr/2]); fflush(stdout);
    }
    vkDeviceWaitIdle(dev); vkDestroyBuffer(dev,A.b,0);vkFreeMemory(dev,A.m,0);vkDestroyBuffer(dev,O.b,0);vkFreeMemory(dev,O.m,0);
  }
  return 0;}
