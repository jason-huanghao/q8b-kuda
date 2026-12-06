# LOG — KUDA on Linux, Radxa Dragon Q8B

## 2026-12-06 Phase 0 (agent runs ON the board, not over SSH)
- Host: radxa-dragon-q8b, Ubuntu 26.04.1, kernel 7.0.11-10-qcom, aarch64, 8 cores, 30 GiB RAM, 15 GiB swap, NVMe 953G (949G free).
- Network: wlan0 (LAN address redacted) up; eth0/eth1 down. github.com reachable (HTTP/2 200).
- Because the agent runs locally, no SSH key/Mac scp step is needed; the Phase-0 exit test ("ssh board true") is replaced by "tools run locally".
- Mesa 26.2.7 kisak, libvulkan 1.4.341, radxa-firmware 0.2.44. Turnip device: "Turnip Adreno (TM) 690", Vulkan 1.3.354, driverID MESA_TURNIP; llvmpipe also present as GPU1.
- GPU devfreq 3d00000.gpu: governor simple_ondemand, 270..690 MHz (8 OPPs), governors: userspace, simple_ondemand (no "performance").
- CPU policy0 (A78C?, 0.3-2.44 GHz) and policy4 (X1C, 0.83-3.0 GHz), both governor=ondemand.
- Missing: g++, cmake, ninja, glslc, glslangValidator, spirv-val, clang, meson. dmesg + /sys/kernel/debug need root. sudo needs a password (user runs sudo).
- NOT on disk: qwen3-4b.gguf, any ewokos checkout.
- Note: apt-get -s showed that adding libdrm-dev would DOWNGRADE kisak's libdrm2; avoided.

## 2026-12-06 Phase 0 close / Phase 1 prep
- User ran scripts/00-sudo-setup.sh: g++ 15.2, cmake 4.2.3, ninja, glslc 2026.1, spirv-val, validation layers installed; dmesg readable (until reboot).
- Sources cloned (scripts/fetch-sources.sh): ewokos c409974, hardwares 3af01f1, projects 10ad462 (match brief). llama.cpp pinned at 2ed8d0971bdc7b488dd58d21fd6ce1a0dc2b5737 (b13024) -> notes/llama.cpp.pin.
- FINDING (limits): Turnip maxStorageBufferRange = 134217728 (128 MiB) while model is 2.32 GiB and lm_head/embedding tensors are >128 MiB. SSBO-binding port is therefore not viable for big weights; Turnip exposes bufferDeviceAddress=true (also shaderInt8, shaderFloat16, storageBuffer16BitAccess; storageBuffer8BitAccess=false; subgroupSize 64..128, shared mem 32768, maxPushConstantsSize 256, VK_KHR_shader_integer_dot_product). Plan: BDA (buffer_reference) + push constants.
- FINDING (heap): single memory heap 23.02 GiB, 4 memory types (flags 0x7, 0xf, 0xb, 0x11); allocation limit 0xffffffff per allocation (maxMemoryAllocationSize), i.e. 4 GiB-1.
- Bandwidth bench bug #1 (mine): first vk_bw build used SSBO bindings > maxStorageBufferRange; 1 GiB row printed 349 GB/s (impossible) -> discarded. Rewritten with BDA.
- Bandwidth bench bug #2 (mine): read_sum wrote groups*256*16 B into a 4 MB buffer -> msm "gpu fault ... dir=WRITE type=TRANSLATION", hangcheck recover, offending task named vk_bw; GPU recovered and subsequent runs worked. (Useful: Linux msm recovers + names the task; EwokOS wedged instead.)
- UNPINNED smoke run (GNOME running, simple_ondemand; NOT a result): read_sum 56-47 GB/s @64-1024 MB, copy(r+w) ~58 GB/s @256 MB. Official numbers will come after pin-clocks + multi-user.target.
- EwokOS compiler stack: shaders are compiled offline by tools/generate.c with a VENDORED MESA (pglcompiler frontend pinned to mesa main f45825a0 2026-09-04; backend = freedreno ir3 in system/libs/adrenocompiler). Installed Linux Mesa is 26.2.7 (kisak). So Phase 3 is "same compiler family, different Mesa snapshot", not different compilers.
- EwokOS memory model: device pointer == CPU VA of an shm segment (unified); launch maps each pointer param to an SSBO binding (g2d_canvas_shm_subrange), scalar params to 'uniform int pN' via records. ops.q8b is NOT checked in; built by tools/Makefile.host (needs host-compilable vendored mesa).
