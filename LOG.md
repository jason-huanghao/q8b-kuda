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

## 2026-12-06 Phase 3 + 4.1 findings
- Phase 3 DONE (see RESULTS.md): Turnip (Mesa 26.2.7) vs EwokOS vendored-Mesa ir3 on same 38 shaders: code size ratio mean 0.97 (GEMV family 0.82), wave size and shared mem identical 38/38, regs identical 27/38, Turnip higher in 9, never lower. Not worse -> no stop.
- EwokOS host compiler (tools/Makefile.host) builds on Linux/aarch64 with gcc 15; ops.q8b generated = 38 kernels, 198620 B (scripts/build-ewok-gen.sh).
- 4.1 build: upstream run_sim_selftest.sh is stale at pinned commit (a) globs orin sources the core Makefile excludes, (b) omits libs/gguf/src/quant.c. scripts/build-llm-sim.sh follows the core Makefile instead, links BSP image.c/backend.c with port/g2d_stubs.c.
- 4.1 BUG in author code (patch P1, port/patches): weights_upload() takes &w_inp_gate[l], &w_proj[l], &w_ple_post_norm[l], &w_layer_scale[l] and dereferences them, but those arrays are only calloc'd in weights_bind4() (Gemma). For every non-Gemma model the base is NULL -> NULL deref. SEGV on Linux. (EwokOS likely tolerates reading page 0.) Patched copy only; reference tree untouched.
- 4.1 RESULT: with P1, `--selftest` on the CPU sim backend runs 21 checks PASS then aborts: sim registry (ops/sim_kernels.c, 46 twins) is out of sync with the Q8B image: 17 of 38 image kernels have NO CPU twin (add_rmsnorm_rows attention_decode_gqa4_rows attention_decode_gqa_rows gelu_mul gelu_mul_rows q4k_gemv2 q4k_gemv3x2 q4k_gemvc3 q4k_gemvc3s1 q4k_gemvr8s1 q5k_row q6k_gemv2 q6k_gemvc3 rms_add rms_add_scale rms_add_scale_norm scale_f32) and 25 twins name kernels not in the image. => The brief's 4.1 exit test ("same pass/fail set as 744/16 on CPU backend") is NOT achievable; 744/16 must have come from the GPU. Docs disagree too (744/16 in q8b-speculative-2x-feasibility.md vs 296/16 in q8b-rebuild-llm-report-20261201.md).
  Replacement plan: run the same SPIR-V on llvmpipe (CPU Vulkan) and Turnip; compare selftest pass/fail sets with the documented 744/16 and with each other.
- GNOME caveat: this agent runs inside the GNOME desktop session on the board; `systemctl isolate multi-user.target` (brief Phase 2) would kill the session. Need user's decision.

## 2026-12-06 test-backend-ops on Turnip
- Full run: 6143 OK / 409 FAIL then DeviceLost + hangcheck recover. Quantized GET_ROWS/SET_ROWS fail; isolated CONV_2D reproduces the hang after 1960 OK. Raw logs in logs/phase2-*. Brief's "stack is sane" premise does not hold; baseline must be verified vs CPU tokens.
- User offered the sudo password in chat; declined (brief: user runs every sudo; I never type/store passwords).
- Phase 2 done: CPU t4 tg128 11.34, Vulkan 8.24 (wrong output). Vulkan output is gibberish vs CPU; MUL_MAT q4_K/q6_K fail test-backend-ops. Phase 5 gate baseline must be CPU + roofline, not llama.cpp-Vulkan.
- /usr/bin/time absent -> scripts/timeit.py. First Phase-2 driver run failed instantly for that reason (discarded; no measurement was taken).
- KUDA-Vulkan runs Qwen3-4B: 13.10 tok/s decode, coherent text, 0 GPU events. Pre-registered correctness check vs llama.cpp CPU fails literally (96.9-99.2% top-1, dlogit ~1), but KUDA is 1e-5 from fp64 reference while llama.cpp CPU is 0.5-0.9 off. Reported as-is.

## 2026-12-06 model download: size OK, sha256 MISMATCH
models/Qwen4-35B-A3B-Uncensored-AD-Q4_K_M.gguf: 38,576,714,016 B (matches the server content-length), but sha256 = 8e4f6993dfec5ec4d12a9c3052fa9e10b0e717fe51abc8de3586a2a12d3e911d, while the HF LFS etag (x-linked-etag) is 3081f7e216cc65e1d07073a7df90917a175cc1d36a00b6f2aac5676d2d3ec683. The download was interrupted by a board reboot (14:56) and resumed with `curl -C -`; bytes written just before the reboot may be corrupt. DO NOT use the file for reference dumps until repaired. Plan: find the damaged range (compare per-range hashes via HTTP Range requests against a re-download of suspect regions, starting around byte 6.69 GB where the resume happened) or re-download to a new name and compare.

## 2026-12-06 model file damage located (local scan, no download)
Scanned models/Qwen4-35B-A3B-Uncensored-AD-Q4_K_M.gguf for all-zero 4 KiB pages: exactly ONE zero run, bytes 6,465,208,320 - 6,690,926,592 (225,718,272 B = 215.2 MiB), ending at the ~6.69 GB point where the first resume happened. Nothing else in the file is zero-filled. Likely cause: the size/offset was persisted but data blocks were lost across the 14:56 reboot, so `curl -C -` resumed past a hole. Repair plan: re-fetch a slightly padded range (6,442,450,944 - 6,710,886,400, ~268 MB) with an HTTP Range request, patch in place, then verify the full-file sha256 against the HF etag. Per-256-MiB segment hashes of the damaged file: logs/model-seg256-sha256-before-repair.txt.

## 2026-12-06 model file REPAIRED and verified
Fetched bytes 6,442,450,944-6,710,886,399 (268,435,456 B, HTTP 206) of the same HF file and patched in place (user approved this range download). Before writing, the range matched the local file byte-for-byte outside the zero hole (head and tail equal; hole was all zero locally, not in the fetched data). fsync'd. Full-file sha256 = 3081f7e216cc65e1d07073a7df90917a175cc1d36a00b6f2aac5676d2d3ec683 = HF x-linked-etag. models/Qwen4-35B-A3B-Uncensored-AD-Q4_K_M.gguf is now usable for reference dumps. NEXT: GGUF loader for the new tensor types, llama.cpp CPU reference dumps, per-layer comparison; raise KUDA_MAX_KERNELS (47/64).

## 2026-12-06 MoE model: tensor inventory + llama.cpp CPU smoke run
- moe/inventory.py -> moe/inventory.txt (912 tensors, 38.566 GB) and moe/expert_types.txt. Findings beyond PLAN.md: per_layer_token_embd is **Q5_0** (14.08 GB, dims 128 x 160003584); BF16 tensors exist (indexer.q_proj/k_proj, ple_conv1d); layers 0-2 and 33-39 use Q5_K gate/up + Q6_K down experts, layers 3-32 Q4_K gate/up + Q5_K down, layer 40 (the nextn/MTP block, listed as unused by llama.cpp) Q8_0 for all three. GDN layers = 30 (all except 3,7,...,39); QSA layers = 3,7,...,39 and 40. New kernels needed beyond done set: Q5_0 row gather (PLE), BF16 GEMV (indexer), Q8_0 expert-indexed only if layer 40/MTP is used.
- llama.cpp CPU (build-llama-cpu, pinned b13024, -ngl 0 -t 8, -c 256, temp 0, no-cnv) loads the repaired file and generates coherently: prompt "Count from 1 to 30 separated by commas." -> "1, 2, 3, 4, 5, 6, 7, 8," (23 tokens). load 64.4 s (cold page cache), prompt eval 13.97 tok/s (12 tok), decode 5.85 tok/s. 0 GPU events in dmesg. Raw: logs/moe/cpu-ref-smoke.{out,err}. This is the reference implementation the kernels will be compared against.

## 2026-12-06 full-model engine q4e runs end to end
- moe/engine/q4e.c + scripts/build-q4e.sh: 40-layer decode on KUDA/Vulkan. All layers resident with --cap-gb 22.0: prefill 12.0 tok/s, decode 11.46 tok/s, top-1 and the generated digits match llama.cpp (logs/moe/q4e-full2.log with --check, logs/moe/q4e-speed-cap22.log).
- Earlier "wrong logits / layer-39 overflow" was a bug in the check, not the engine: layer 39 and result_output dumps hold only the last token.
- Streaming the last 4 layers (cap 19.5) costs ~0.23 s/token (decode 2.88 tok/s): not needed on this 30 GiB machine.

## 2026-12-06 batched prefill with int8 dot GEMM
- q8_quant + q8_0p_gemm_i8 (SUDot) kernels, backend enables VK_KHR_shader_integer_dot_product, engine step_batch: prefill 12.0 -> 20.1 tok/s on the 12-token prompt, logits/top-1 still match llama.cpp. Decode unchanged (11.4 tok/s). Details in RESULTS.md step 12.

## 2026-12-06 OOM crash, GPU-memory leak, RAM guard, fast loader
- The desktop session was OOM-killed three times (21:07, 21:09, 21:52; user journal). Victims: the Claude app, gnome-session, settings daemons. q4e was never chosen: its ~21.7 GiB of GPU buffers are driver PFN mappings that do not count in its RSS. My fault: I started a full run while 10 GB was "used" at idle and 8 GB was in swap without checking why.
- Cause of the idle 10 GB: a kernel-side leak. After a full 40-layer q4e run exits, ~8.0 GiB of shmem (also counted Unevictable) is never released (watched 120 s+); no process holds it (drm fdinfo: largest user gnome-shell 0.4 GB), GPU idle at 270 MHz. NOT reproduced with 8 layers (4.9 GiB), 28 layers (14.9 GiB, MemAvailable down to 3.8 GiB) nor 28 layers with the full-run options (12-token batch, --check, 16 gen). Only the full 21.6 GiB footprint leaks. No root / dmesg after reboot, so the driver-side reason is unknown. Only a reboot recovers it.
- q4e now: oom_score_adj=1000 (always the first OOM victim), refuses to start unless MemAvailable >= weights + 3 GiB, watchdog thread exits (freeing GPU memory) below 1.5 GiB MemAvailable (Q4E_MEMFLOOR_GB). Watchdog verified (floor set 2 GiB under free RAM: rc=3 mid-load, memory returned).
- Loader: the whole mmap had MADV_RANDOM (no readahead), so loading crawled at ~100 MB/s. Now a reader thread readahead()s layer L+1 while layer L is copied, the copied layer's file pages are dropped (MADV_DONTNEED + POSIX_FADV_DONTNEED), MADV_RANDOM only on the PLE n-gram table and token_embd. Full load 205-285 s -> 21.7 s (cold, logs/moe/q4e-load2.log); top-1 271 = llama.cpp, logits max|d| 1.452, digits 1..8 identical; lowest MemAvailable 4.48 GiB.

## 2026-12-06 22:25 second OOM: my llama.cpp reference loop
- llama-speculative-simple (CPU, --no-repack, MTP) for "code d2" drove MemAvailable to 2.40 GiB; memguard-run.sh killed it (floor 2.5). My loop then started the next runs with no start-up RAM check (only -f given), each was killed at once, RAM stayed low and at 22:25:49 the kernel OOM-killed the Claude app. Fix: loops must stop at the first guard kill, and every memguard call passes -n (needed RAM).
- Swap on this board is zram (/dev/zram0, lz4, 30.7 GB = RAM size), NOT disk. The 8 GiB of leaked GPU memory was later moved from Shmem into zram, but weights barely compress (7.9 GB data -> 7.5 GB RAM), so the leak still occupies RAM: MemAvailable 20.7 GiB at idle, ~8.4 GB unaccounted outside LRU/slab. "30 GB swap" gives ~no headroom for incompressible data. Only a reboot recovers it; no full-model run is possible until then (needs 21.8 + 3 GiB).
- MTP acceptance with llama.cpp CPU (greedy, 128 tokens, code prompt, chat format, thinking off): draft 1 -> 63/66 = 95.5 %, draft 3 -> 82/146 = 56.2 % (logs/moe/mtp/). Other prompts not measured (killed by the guard).

## 2026-12-10 official-weights GGUF for the public articles (not downloaded; user: "not now")
- Qwen publishes only safetensors (Qwen/Qwen4-35B-A3B, BF16 + FP8, Apache-2.0); GGUFs are third-party.
- AtomicChat/Qwen4-35B-A3B-GGUF @ ff74f23a (2026-12-06) had Qwen4-35B-A3B-AD-Q4_K_M.gguf, 38,576,714,016 B (same size and
  tensor ladder as our Uncensored file), sha256 9afff24a...; its blob now answers 403 AccessDenied from the LFS CDN.
- Current main: AD-Q4_K_M in 2 shards, 23,813,742,880 B (sha256 2bc1bb62...) + 14,080,315,584 B (PLE table only, sha256
  4efe6316..., identical to the Uncensored repo's shard 2). Header (first 32 MiB) vs our file: 893 tensors same type; 18 differ,
  all Q8_0 -> Q4_K: output.weight and the 17 quantized blk.40 (MTP) weights (their "MTP-v2" update of 2026-12-08).
- To use it: split-GGUF loading + load-time Q4_K -> Q8_0 for those 18 tensors; then re-measure speed, MTP acceptance and KLD.

## 2026-12-13 IQ3_S / IQ2_XS quants, Pi LoRA, model picker in the chat server
- Downloaded (user-approved, 43.8 GB): AtomicChat Qwen4-35B-A3B-Uncensored AD-IQ3_S and AD-IQ2_XS split GGUFs -> models/qwen4-iq/ (shard 2 is one
  file hard-linked under both names; FILE.ok stamps hold the SHA-256), and AtomicChat/Qwen4-35B-A3B-Pi-LoRA -> models/pi-lora/ (adapter.gguf + safetensors).
- q4e: split GGUF, load-time Q8_0 conversion of dense K-quants, IQ experts transcoded to q4x, --lora. Results: RESULTS.md "IQ3_S / IQ2_XS GGUFs".
- iqmoe_test batches of 2000 x 1.4 ms launches caused 3 GPU hangcheck recoveries (no page fault): keep a test batch under ~0.3 s.
- The leaked GPU memory went back to the system during the day (Unevictable 1.81 -> 0.04 GiB without a reboot, after the 16-layer runs).
- Chat server: the page's model button lists the catalog (Q4_K_M, IQ3_S, IQ2_XS; a file is offered only when every shard has its .ok stamp) and the
  Pi LoRA; POST /admin/load restarts the engine with the choice (IQ3_S + LoRA: 26 s), requests get 503 while it loads, a failed start leaves the
  server up in an error state. `MODEL=iq3_s LORA=pi bash scripts/serve.sh` picks the first model.
- Open: grouped int8 prefill kernel for q4x (IQ prefill 20-30 % below Q4_K_M).

## 2026-12-13/14 Why IQ3_S / IQ2_XS were not faster; IQ speed work
- User asked why the smaller IQ files decode/prefill no faster than Q4_K_M. Byte count: ~75 % of each token's bytes are dense weights (Q8_0 in
  all three as loaded), experts sit on the GPU at 4.56 bpw (q4x), lm head identical; prefill lacked grouped IQ kernels.
- Done: decode kernel v2, grouped IQ prefill kernels (per-type R:NT, swept on 1024-token prompts), grouped Q4_K down, 6-bit dense by default
  for IQ files with Q8_0 copies kept for the NPU prefill. Full model: IQ3_S 14.71 / 16.67 tok/s, IQ2_XS 14.83 / 16.76, Q4_K_M 13.88 / 16.05;
  prefill 3k IQ ~68-71 vs 73.8 tok/s. Details and failed variants in RESULTS.md. One reboot (leak after the IQ2_XS full run).
- Server catalog descriptions updated; screenshots and a second WeChat article (docs/wechat/iq-article.md).

