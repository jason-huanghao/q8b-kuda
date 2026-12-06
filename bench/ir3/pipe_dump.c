// pipe_dump: create a compute pipeline for every kernel of an ops.vkk so Mesa's IR3_SHADER_DEBUG=disasm can dump them.
#include <vulkan/vulkan.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "kuda_vk_image.h"
#define CK(x) do{VkResult r_=(x); if(r_){fprintf(stderr,"%s:%d %s = %d\n",__FILE__,__LINE__,#x,r_);exit(1);}}while(0)
int main(int argc,char**argv){
  FILE*f=fopen(argv[1],"rb"); fseek(f,0,SEEK_END); long n=ftell(f); rewind(f); uint8_t*img=malloc(n); if(fread(img,1,n,f)!=(size_t)n)return 1;
  struct kvk_header*h=(void*)img; struct kvk_record*r=(void*)(img+h->header_bytes);
  const char*only=argc>2?argv[2]:0;
  VkApplicationInfo ai={VK_STRUCTURE_TYPE_APPLICATION_INFO,0,"pd",1,"x",1,VK_API_VERSION_1_2};
  VkInstanceCreateInfo ici={VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,0,0,&ai}; VkInstance inst; CK(vkCreateInstance(&ici,0,&inst));
  uint32_t np=0; vkEnumeratePhysicalDevices(inst,&np,0); VkPhysicalDevice pds[8]; vkEnumeratePhysicalDevices(inst,&np,pds);
  VkPhysicalDevice pd=0; for(uint32_t i=0;i<np;i++){VkPhysicalDeviceProperties p;vkGetPhysicalDeviceProperties(pds[i],&p);if(strstr(p.deviceName,"Turnip")){pd=pds[i];break;}}
  float pr=1; VkDeviceQueueCreateInfo qi={VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,0,0,0,1,&pr};
  VkPhysicalDeviceBufferDeviceAddressFeatures bda={VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES,0,VK_TRUE};
  VkDeviceCreateInfo di={VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,&bda,0,1,&qi}; VkDevice dev; CK(vkCreateDevice(pd,&di,0,&dev));
  for(uint32_t i=0;i<h->kernel_count;i++){
    if(only && strcmp(only,r[i].name)) continue;
    VkPushConstantRange pcr={VK_SHADER_STAGE_COMPUTE_BIT,0,r[i].push_bytes};
    VkPipelineLayoutCreateInfo pli={VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,0,0,0,0,1,&pcr}; VkPipelineLayout pl; CK(vkCreatePipelineLayout(dev,&pli,0,&pl));
    VkShaderModuleCreateInfo si={VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,0,0,r[i].spv_bytes,(uint32_t*)(img+r[i].spv_offset)}; VkShaderModule sm; CK(vkCreateShaderModule(dev,&si,0,&sm));
    VkComputePipelineCreateInfo ci={VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,0,0,{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,0,0,VK_SHADER_STAGE_COMPUTE_BIT,sm,"main"},pl};
    fprintf(stderr,"\n##### KERNEL %s #####\n",r[i].name); fflush(stderr);
    VkPipeline p; CK(vkCreateComputePipelines(dev,0,1,&ci,0,&p));
  } return 0;}
