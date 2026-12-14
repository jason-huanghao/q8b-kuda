# RESULTS — KUDA on Linux, Radxa Dragon Q8B (SC8280XP / Adreno 690)

Status: Phase 0 done, Phase 1 partial (bandwidth official run pending clock pin), Phase 3 DONE, Phase 4 started.
Everything below is quoted from files in logs/ unless marked.

## Phase 3 — is the compiler the same?  (logs/phase3-compare.csv)
Compared per kernel: EwokOS toolchain output (vendored Mesa main f45825a0, ops.q8b built by tools/generate.c on this board)
vs Turnip in Mesa 26.2.7 (kisak) via `IR3_SHADER_DEBUG=disasm,nocache`, on the *same* 38 shaders
(converted GLSL ES 3.10 -> Vulkan GLSL 450 by port/convert_shaders.py; binary size = ir3 dwords).

| metric (38 kernels) | result |
|---|---|
| code size, Turnip/EwokOS (dwords) | min 0.75, max 1.12, mean 0.97; the 11 q4k/q6k GEMV-family kernels: mean 0.82 (Turnip smaller) |
| kernels where Turnip code is >10% bigger | 3 of 38: q6k_row 1.12, rms_add_scale 1.11, rms_add_scale_norm 1.12 (all tiny/non-hot) |
| full-register footprint | identical in 27/38; Turnip higher in 9 (e.g. attention_decode_gqa_sc 15->21, add_rmsnorm 6->8, vec_add 2->3); none lower |
| wave size (double_threadsize) | identical in 38/38 |
| shared memory | identical in 38/38 |
| constlen | Turnip <= EwokOS in 37/38 (attention_decode_gqa_sc 12 -> 16) |
| hot kernels: q4k_gemvc3s1 | EwokOS 2240 dw, 32 regs; Turnip 1670 dw, 32 regs, max_waves 4 |
| q6k_gemvc3 | EwokOS 4064 dw, 48 regs; Turnip 3232 dw, 48 regs, max_waves 2 |

Conclusion (evidence = table above): Turnip is NOT materially worse than the author's compiler; same ir3 family, same wave sizes and
LDS, equal or smaller code for the bandwidth-critical GEMV kernels. Stop-condition of Phase 3 ("if Turnip is materially worse") NOT triggered.
Caveat: static compile stats only; they do not prove equal run time (scheduling, nops, cache behaviour). Runtime comparison is Phase 5.

## Phase 1 — silicon facts (partial)  (LOG.md, logs/)
- Kernel 7.0.11-10-qcom, Mesa 26.2.7 kisak, radxa-firmware 0.2.44, Turnip "Adreno (TM) 690" Vulkan 1.3.354.
- GPU devfreq 270..690 MHz, governors simple_ondemand/userspace. CPU: A78C cluster 0.3-2.44 GHz, X1C 0.83-3.0 GHz.
- Single memory heap 23.02 GiB; maxStorageBufferRange = 128 MiB (=> KUDA port needs bufferDeviceAddress, which Turnip exposes).
- Bandwidth: UNPINNED smoke runs only (not results). Official run pending.

## Phase 4 — port (in progress; 4.1-4.3 done, 4.4 needs the model)
- port/convert_shaders.py: 38/38 kernels -> Vulkan GLSL 450 (buffer_reference + push constants), glslc OK, spirv-val OK -> ops.vkk.
- EwokOS host compiler builds and runs on Linux/aarch64 (gcc 15): ops.q8b = 38 kernels, 198620 bytes.

## Discrepancies found in the brief's premises (not mine to hide)
- "744 pass / 16 known failures" selftest baseline: the author's own docs also say 296/16 (q8b-rebuild-llm-report-20261201.md:19) — different selftest revisions. Will measure, not assume.
- upstream projects/llm/scripts/run_sim_selftest.sh does not build at the pinned commit (globs orin sources the core Makefile deliberately excludes).

### Phase 4 results so far (all raw logs in logs/)
| step | result | evidence |
|---|---|---|
| shader conversion | 38/38 kernels -> Vulkan GLSL 450 (BDA + push constants), glslc + spirv-val clean | port/convert_shaders.py |
| 4.1 CPU-sim build | builds; selftest aborts after 21 PASS: 17/38 image kernels have no CPU twin (sim registry stale) -> brief's 4.1 exit test unachievable | logs/phase4.1-selftest-cpusim.log, LOG.md |
| 4.3 vec_add (API->Vulkan) | PASS offsets 0/4/16/64 on Turnip AND llvmpipe, Khronos validation layer on, no messages | port/test/vk_vec_add.c |
| 4.3 llm --selftest, Vulkan backend, Turnip | 508 pass / 14 fail (Gemma-4 skipped, see below); 3.5 s; no GPU fault in dmesg | logs/phase4-selftest-vk-turnip.log |
| same, llvmpipe (CPU Vulkan, same SPIR-V) | pass/fail counts in log: 7 fail; all tiny | logs/phase4-selftest-vk-llvmpipe.log |

- All failures on both devices are `batch==incr` (same class as the author's documented "known" failures), tolerance 1e-5 abs.
  Turnip: 14 (qwen2-quantized all 8 positions, up to 1.8e-4; mistral 1, qwen3 1, phi3 4 at ~1.5e-5). llvmpipe: 7 (<=3.1e-5).
  The failing sets are NOT identical between devices; qwen2-quantized is ~10x larger on Turnip. Not yet explained (fp32 reassociation/FMA is the
  likely cause; unproven). Real-model numerics vs llama.cpp CPU will decide whether it matters.
- Cannot claim "same failing set as the author's 744/16": the selftest revision/config differs (522 checks here vs 760), Gemma-4 excluded.
- Gemma-4 is out of scope: its LLM_HOST code paths (k_scale, g4_ple_prepare) dereference device pointers on the host, impossible with BDA.
- Patches (copies only, reference tree untouched): P1/P2 NULL-guards (port/patches/P1-P2-engine-null-guards.diff), P3 selftest skip-G4.

## Phase 2 — stock llama.cpp stack sanity (test-backend-ops, Vulkan0 = Turnip Adreno 690) — FINDING
The brief assumes the stock stack is sane ("a KUDA failure is not blamed on the stack"). Measured, it is NOT fully sane:
| run | result | evidence |
|---|---|---|
| full `test-backend-ops test -b Vulkan0` | 6143 OK / 409 FAIL, then `vk::DeviceLostError` (exit 134); dmesg: `hangcheck detected gpu lockup rb 0`, `hangcheck recover!`, offending task = test-backend-ops | logs/phase2-test-backend-ops-vulkan.log, logs/phase2-tbo.dmesg0 |
| `-o GET_ROWS` | all quantized src types FAIL; f32/f16/bf16/i32 OK; no GPU event | logs/phase2-tbo-GET_ROWS.log |
| `-o SET_ROWS` | quantized dst types FAIL; f32/f16/bf16/i32 OK; no GPU event | logs/phase2-tbo-SET_ROWS.log |
| `-o CONV_2D` (isolated) | 1960 OK / 0 FAIL, then device lost + hangcheck: reproducible GPU hang with unmodified llama.cpp ops | logs/phase2-tbo-CONV_2D.log |
Consequences: (1) every llama.cpp-Vulkan baseline number must be cross-checked against the CPU build's tokens before use (llama.cpp keeps token_embd on CPU, so it may still be valid — to be verified, not assumed);
(2) the Linux msm driver recovers from such hangs (hangcheck) and names the task; (3) CONV_2D is a stack-level hang reproducer for Phase 6 reference. None of these GPU events came from KUDA.

## Phase 1 — official bandwidth run (clocks pinned: CPU performance 2.44/3.0 GHz, GPU 690 MHz fixed; desktop idle; GNOME running — protocol deviation noted in PROTOCOL.md)
Raw: logs/phase1/bandwidth-094254.txt (earlier bandwidth-094104-ABORTED-vkbw-outbuf-bug.txt = my own vk_bw output-buffer bug at groups=16384, kernel recovered; dmesg GPU events during the valid run: 0)
| path | best config | median GB/s (3 reps) |
|---|---|---|
| GPU Vulkan read_sum (BDA, host-visible mem) | groups=1024, 256 MB | 59.3 (range 59.1-59.5); 1 GiB: 57.1 |
| GPU Vulkan copy (counts r+w bytes) | groups=1024, 4 MB / 256 MB | 62.3 (4 MB, cache-affected) / 56.7 (256 MB) |
| CPU read_sum | 1 thread | 24.9 |
| CPU read_sum | 4 threads | 30.9 |
| CPU read_sum | 8 threads | 29.4 (best-of-5 up to 37, median 29.4) |
| CPU memcpy (r+w) | 1 / 4 / 8 threads | 36.1 / 32.4 / 29.7 |
Notes: read_sum at larger group counts drops (e.g. 16384 groups @256 MB: 47.4) because the shader writes groups*256*16 B of partial results; groups=1024 is the representative configuration.
Roofline (weights-streaming bound = bandwidth / model file bytes 2,497,281,120 B; ignores KV cache and the token_embd table not being read in full):
- GPU: 59.3e9 / 2.497e9 = ~23.7 tok/s ceiling.  CPU (4 thr read): 30.9e9 / 2.497e9 = ~12.4 tok/s ceiling.
- The author's 46.69 GB/s figure (EwokOS, ceiling ~18.8 tok/s) is below what Linux/Turnip reads here (59.3 GB/s), at least for this pure read kernel.

## Phase 2 — llama.cpp baselines (model sha256 verified = pinned; clocks pinned; desktop idle; dmesg GPU events during runs: 0)
Raw: logs/phase2/*.json|.time|.snap, logs/phase2-driver.log. 5 runs after 1 warm-up each; mean ± sample stddev.
| config | pp512 t/s | tg128 t/s | tg128 as % of roofline |
|---|---|---|---|
| llama.cpp CPU, 4 threads | 42.28 ± 0.33 | **11.344 ± 0.029** | 91% of 12.4 (CPU read roofline) |
| llama.cpp CPU, 6 threads | 48.78 ± 0.09 | 11.032 ± 0.016 | |
| llama.cpp CPU, 8 threads | 62.05 ± 0.13 | 10.172 ± 0.099 | |
| llama.cpp Vulkan (Turnip) -ngl 99 | 66.07 ± 0.34 | 8.238 ± 0.206 | 35% of 23.7 (GPU read roofline) — BUT OUTPUT IS WRONG, see below |
Best CPU setting for decode = 4 threads (tg), for prefill = 8 threads (pp).

### FINDING — llama.cpp-Vulkan on Turnip produces garbage for Qwen3-4B Q4_K_M
- Greedy 128-token generation, prompt bench/prompt.txt, same model/seed: CPU gives coherent text; Vulkan differs from the 2nd byte and is gibberish ("Vasolah chased运营inator…"). logs/correct/prompt-{cpu,vk}.txt
- Not token_embd (-ot token_embd=CPU: same garbage), not flash-attn (-fa off: different garbage). logs/correct/diag-*.err
- Root cause class: `test-backend-ops -o MUL_MAT` on Vulkan0: q4_K 73 OK / 51 FAIL, q6_K 30 / 34, q8_0 106 / 2, f16 403 / 0 (no GPU events). K-quant mat-vec/mat-mul is numerically wrong on this driver+llama.cpp combination.
- Consequence: the 8.2 tok/s Vulkan number is "speed of a wrong computation" and is NOT a valid baseline for the Phase 5 gate. The valid baselines are CPU 11.3 tok/s and the roofline. (Earlier count of "11 MUL_MAT FAIL" from the full log was a mis-parse of mine: the log prints cascaded op names on one line.)

## Phase 4.4 — KUDA-Vulkan on Qwen3-4B (real model, Turnip, KUDA backend_vk.c + ops.vkk)
Raw: logs/correct/*, logs/phase5/*, logs/phase5-kuda-speed.log. No `gpu fault`/`hangcheck` during any KUDA run (dmesg delta 0).
### Speed (decode, 128 greedy tokens from a 59-token prompt, ctx 2048, clocks pinned, desktop idle; 1 warm-up + 5 runs)
| engine | tg128 tok/s | vs llama.cpp CPU | % of read roofline | output correct? |
|---|---|---|---|---|
| **KUDA-Vulkan (Turnip)** | **13.10 ± 0.01** (program) / 12.84 (external wall-clock slope, 32→160 tokens) | **1.155x** | 55% of 23.7 (GPU) | yes (see below) |
| llama.cpp CPU, 4 thr | 11.344 ± 0.029 | 1.00 | 91% of 12.4 (CPU) | reference |
| llama.cpp Vulkan | 8.238 ± 0.206 | 0.73 | 35% | NO - garbage output |
Program and external stopwatch agree within 2% (limit 5%). Caveat: llama-bench tg128 and KUDA --gen-ids are not the identical harness (KUDA context depth 59..187, llama-bench depth 0); both are 128 greedy tokens.
### Correctness
Pre-registered criterion (teacher-forced top-1 >= 99% AND max|dlogit| <= 0.05 vs llama.cpp CPU, 3 prompts, 128 tokens): **FAILED literally**.
| prompt | free-run first divergence | teacher-forced top-1 | max abs dlogit first 16 pos (vs llama.cpp CPU) |
|---|---|---|---|
| bench/prompt.txt | 80 | 127/128 = 99.2% | 1.287 |
| bench/prompt2.txt | 7 | 124/128 = 96.9% | 1.119 |
| bench/prompt3.txt | 27 | 126/128 = 98.4% | 0.859 |
Diagnosis (post-hoc, not pre-registered - labelled as such): vs the engine's own fp64 reference (llm_ref_forward: host fp64 math on dequantized GGUF weights), prompt2 positions 0/7/15:
KUDA-Vulkan max|dlogit| = 2.0e-5 / 3.6e-5 / 1.0e-5 ; llama.cpp CPU max|dlogit| = 0.94 / 0.82 / 0.55. So KUDA is ~1e-5 from exact math; the llama.cpp CPU reference carries the ~0.5-0.9 noise (it quantizes activations to Q8_K). Disagreements occur at near-ties of the CPU's own top1-top2 gap (0.018, 0.039, 0.05, 0.06, 0.20, 0.28, 0.39).
Limits of this evidence: the fp64 reference is the author's code (shares graph semantics with KUDA; llama.cpp CPU agreeing within ~1 logit on a ~40 scale and producing coherent text argues the graph is right); only 3 positions checked in fp64.
Greedy free-run texts are coherent for KUDA (logs/correct/kuda-prompt.out).

## Comparison with the author's reported EwokOS numbers (Adreno 690, hardwares/qcom/8gen3 BSP; docs at pinned commit c409974)
Author (q8b-kuda-gemv-optimization.md §memory-window table + q8b-rebuild-llm-report-20261201.md): Qwen3-4B(-Instruct-2507) Q4_K_M 2.32 GiB, ctx 512, prompt "Count from 1 to 30 separated by commas." (20 tokens after chat template), --temp 0 --ignore-eos, streaming reference vec_add 46.69 GB/s.
Mine: same model file class, same prompt/flags/ctx, `llm_vk --gen`, Linux 7.0.11 + Mesa 26.2.7 Turnip, clocks pinned, 5 runs each (logs/compare/author-proto-*.out).
| metric | author (EwokOS native) | KUDA-Vulkan on Linux | ratio |
|---|---|---|---|
| prefill, 20 tok | 1114 ms (55.7 ms/tok) | 1365 ms (68.3 ms/tok; 1363-1369) | 1.23x slower |
| decode, 16 tok | 15.85 tok/s (15.58-15.85 across 4 runs) | 13.34 tok/s (13.31-13.37) | 0.84x |
| decode, 96 tok | 15.59 tok/s | 13.18 tok/s (13.17-13.19) | 0.85x |
| stream bandwidth ceiling | 46.69 GB/s | 59.3 GB/s (my vk_bw read_sum) | 1.27x HIGHER |
Prefill in both is token-at-a-time (no batched prefill): mine 68.3 ms/tok = decode step 75.9 ms minus lm_head+argmax (~7 ms).
### Where the decode time goes (KUDA_VK_PROF=1, GPU timestamps, 96-token run, 115 steps, 417 launches/step; logs/compare/prof-n96b.err)
sum(kernel) = 72.8 ms/step of 75.9 ms wall; host gap between submits = 0.4 ms/step (0.5%). => bound by GPU kernel time, not by host/submit.
| kernel (shape) | per step | time/step | effective GB/s (bytes from tensor sizes) |
|---|---|---|---|
| q4k_gemv3 gate+up (g=1216, 28.0 MB) x36 | 36 | 33.1 ms | ~30.5 |
| q4k_gemv o/down (g=640, mix 5.9/14.0 MB) x54 | 54 | 13.1 ms | ~35 |
| q4k_gemv3 qkv (g=384, 8.85 MB) x18 + q,k (g=320, 7.37 MB) x18 | 36 | 9.8 ms | ~30 |
| q6k_gemv down (g=640, 20.4 MB) x18 | 18 | 8.1 ms | ~45.6 |
| q6k_gemv lm_head (g=37984, 319 MB) | 1 | 6.4 ms | ~49.6 |
| attention + norms + rope + silu + argmax + q6k v | | ~2.6 ms | |
Q4_K kernels = 77% of GPU time at ~31 GB/s (53% of 59.3); Q6_K kernels reach ~46-50 GB/s (~80%). Bytes/token derived from tensor sizes ~2.49 GB (author used 2.26 GB).
Hypothetical gain (arithmetic, not measured): Q4_K kernels at the Q6_K rate (46.8 GB/s) -> -18 ms/step -> ~17.4 tok/s.
Static ISA (phase 3) showed Turnip code is not larger/worse than the vendored-Mesa ir3 output, so the cause of slow Q4_K is NOT established (candidates in the report to the user).

## Optimization round 1 (Turnip-tuned GEMV + batched prefill) — measured, same protocol as the author's table
Changes (all reproducible: scripts/build-vk-ops-turnip.sh + port/turnip-gemv.cfg + port/patches/make_engine_patch.py P4/P4b):
1. Q4_K fused GEMV (q4k_gemv3, gate/up + qkv): author's generator config R=8,ksplit=1 -> R=4,ksplit=2 (more workgroups / loads in flight): gate+up kernel 918 -> 600 us.
2. Q6_K GEMV (q6k_gemv): R=4,ksplit=4 -> R=8,ksplit=4 (lm_head 6.41 -> 6.09 ms, down 446 -> 438 us).
3. Prefill 3 tokens per weight read via the engine's existing 3-column stepT (previously 1 token/step), skipping the dead lm_head+argmax during prefill.
Negative/neutral results (kept for the record): buffer_reference_align 16 on weights = no change (918.3 vs 918.3 us); removing all nibble-unpack ALU in q4k_gemv3 (diagnostic, wrong math) = no change (925 vs 918 us) => the kernel is NOT ALU-bound, it is latency/parallelism-bound; q4k single-weight R/ksplit sweeps (4/1, 8/1, 8/2, 16/2) all slower than the shipped 4/2; Q6_K R=2/4/16 variants slower than 8/4. ksplit=4 for Q4_K is invalid (garbage output / GPU hang with msm recover, 8 hangcheck events caused by my own invalid variants q1_r4k4, q1_r8k4; never from the tuned image).
| metric (author's protocol, 5 runs each) | before | after | author (EwokOS) |
|---|---|---|---|
| prefill 20 tok | 1365 ms | **562 ms** (561-563) | 1114 ms |
| decode 16 tok | 13.34 tok/s | **16.70 tok/s** (16.63-16.79) | 15.85 |
| decode 96 tok | 13.18 tok/s | **16.46 tok/s** (16.45-16.48) | 15.59 |
Correctness after changes: teacher-forced top-1 identical to pre-optimization KUDA at 128/128 positions on all 3 prompts; max|dlogit| vs pre-opt 3.7e-5; vs fp64 reference 2.4e-5/3.0e-5/8.6e-6 (prompt2 k=0/7/15); llm --selftest 508 pass / 14 fail with the IDENTICAL failing set as the untuned Turnip run (logs/phase4-selftest-vk-turnip-tuned.log); greedy ids with batched prefill identical to unbatched on 3 prompts x 128 tokens. GPU events during all tuned-image runs: 0.

### Optimization round 1 — remaining profile (tuned image, KUDA_VK_PROF with K as shape key; logs/compare/prof-tuned.err)
| kernel / shape | time per call | effective GB/s |
|---|---|---|
| q4k_gemv3 gate+up (K=2560, 28 MB) | 601 us | ~46.7 |
| q4k_gemv3 qkv / q+k | 200 / 169 us | ~44 / ~43.6 |
| q4k_gemv o_proj (K=4096, 5.9 MB) | 128 us | ~46 |
| **q4k_gemv down (K=9728, 14.0 MB)** | **472 us** | **~29.6 (outlier)** |
| q6k_gemv down (K=9728, 20.4 MB) | 438 us | ~46.6 |
| q6k_gemv lm_head | 6.10 ms | ~52 |
Q4_K down at K=9728 stays at 472-505 us for every R/ksplit tried (R=4/8/16, ksplit=1/2); o_proj reacts to ksplit (187 -> 128 us). So the long-K Q4_K kernel is the one remaining outlier (~3 ms/step, ~5% decode); hypothesis (NOT tested): x (K floats, 38 KB at K=9728) no longer fits the per-SP cache and is re-read from L2 for every block; a fix would stage x chunks in shared memory (kernel rewrite, not a generator parameter).
Long context: 1900-token greedy decode averaged 12.13 tok/s tuned vs 10.25 untuned (same token sequence, hash ea3578483d68 identical); the attention kernel grows with context and is the next lever for long outputs.
Tuned-image soak: 4 x 1900 tokens, 0 GPU events, ids hash identical to the pre-optimization soak (logs/phase6-soak-tuned.log).

## Optimization round 2 (long-K Q4_K GEMV + split-K attention) — measured
Changes (scripts/build-vk-ops-turnip.sh, port/turnip-gemv.cfg, port/native/*.comp, port/patches/make_engine_patch.py P5/P6):
1. `q4k_gemv_long` (generator TH=256, R=4, ksplit=8) for Q4_K with K > 8192 (Qwen3 ffn_down): 472 -> 342 us/call (~29.6 -> ~41 GB/s). Engine patch P5 selects it.
2. `attention_decode_gqa_t` + `attention_decode_gqa_c` (hand-written native Vulkan GLSL, not converted): flash-decoding split-K, workgroup = (KV head, 1 of 8 splits), 4 query heads share each K/V row, online softmax, no 2048-position limit; the combine kernel merges 8 partials. Engine patch P6 selects them for n_head/n_kv_head == 4 and head_dim == 128 only (everything else keeps the author's kernels).
Negative/neutral results (kept for the record):
- x-vector cache hypothesis for Q4_K (probe_xalias, wrong math on purpose): no change -> refuted.
- Attention: prefetching V ahead of the softmax, removing dynamic private-array indexing, cutting shared memory 19.5 -> 11.3 KB, 8 -> 64 workgroups: each changed attention time by < 3% (249-266 us at the 1500-token run).
- Probe with contiguous K/V addressing (wrong math): 92 -> 65 us at the 400-token run, so about 30% of attention time is the KV-cache layout [ctx][kv][hd] (4 KB row stride, 512 B used per workgroup). Not fixed: it needs a KV layout change across the engine's other attention kernels.
Mistakes with GPU consequences (logged): two invalid hand-made Q4_K variants (ksplit=4 single-weight; TH=128/ks8 and TH=256/ks16 with RPW=0) hung the GPU 16 times in total; msm recovered each time. `gen_gemv_th.py` now asserts RPW > 0. The shipped image has caused 0 GPU events in every run, soak included.

| metric (author's protocol, 5 runs each, logs/compare/r2-n*) | round 1 | round 2 | author (EwokOS) |
|---|---|---|---|
| prefill 20 tok | 562 ms | **559 ms** (558-561) | 1114 ms |
| decode 16 tok | 16.70 tok/s | **17.31 tok/s** (17.27-17.34) | 15.85 |
| decode 96 tok | 16.46 tok/s | **17.20 tok/s** (17.18-17.23) | 15.59 |
| decode, 1500 generated tokens (ctx 2048, KUDA_VK_PROF run) | 12.93 | **14.71 tok/s** | - |
Attention per call at the 1500-token run: 523 -> 251 us (+ 5.8 us combine); attention share of GPU time 25% -> 14%.
Correctness: teacher-forced logits vs round 1 image: max|d| 4e-5, top-1 identical at 128/128 positions on all 3 prompts; greedy 1500-token ids identical to the pre-attention-change run (md5 ff4818df62f1 both); `--selftest` (LLM_SELFTEST_SKIP_G4=1): 508 passed, 14 failed, same failing set as round 1 (logs/phase4-selftest-vk-turnip-r2.log). 0 GPU events in all runs.
Where the rest goes (1500-token profile): Q4_K/Q6_K GEMVs run at 41-53 GB/s of the 59.3 GB/s ceiling and are ~80% of the time; attention 14%; ~12 tiny kernels per layer (norm/rope/silu/add, 3-11 us each) cost the rest. Remaining headroom without changing numerics: GEMV bandwidth (41-53 -> at most ~52-55 GB/s) is worth roughly 5-8% overall. CORRECTION (round-3 measurement, logs/compare/prof-r2-n96.err): the small kernels are NOT ~10%. Per decode token they cost add_rmsnorm 2x36x11.2 us = 0.81 ms, q/k rmsnorm 0.27 ms, silu_mul 0.14 ms, rope_qk 0.13 ms, attention merge 0.21 ms = ~1.6 ms of ~58 ms (2.7%); the author's image already fuses the large ones (add_rmsnorm, silu_mul, rope_qk). Gap between gpu_span and sum(kernel) is 0.4 ms/token. Fusion ceiling is therefore ~3% (17.3 -> ~17.8 tok/s).
Round-2 soak (logs/phase6-soak-r2.log): 7 x 1900 greedy tokens (ctx 2048), 14.71-14.74 tok/s (round 1: 12.13 on the same sequence), ids hash ea3578483d68 identical in all 7 and identical to the pre-optimization soak, 0 GPU events, GPU 40-42 C.

## MoE preparation, step 1: Q8_0 GEMV (Qwen4-35B-A3B dense weights are 80% of the bytes per token and mostly Q8_0) — synthetic data, measured
Harness: `port/test/q8gemv_test.c` (random int8 weights/fp16 scales/x, double-precision CPU reference, GPU timestamps via KUDA_VK_PROF), sweep: `scripts/q8-sweep.sh`. All runs PASS (max error / max|y| <= 2e-7), 0 GPU events.
Negative result: kernel on the ORIGINAL GGML layout (34-byte blocks, port/native/gen_q8_0.py, scalar 4-byte loads) = 25.5 GB/s at best (12288x2048), insensitive to workgroup size; 16-byte-load version of it spilled registers (3-4 GB/s). The 34-byte block stride gives every load instruction 64 scattered cache lines.
Fix: repack once at weight-load time (`port/q8_0_repack.h`, in-place permutation of each 8-block unit: 16 B of scales, then 256 B of quants; same size/row stride) and a kernel with aligned 16-byte loads (`port/native/gen_q8_0p.py LG R TH S`; LG lanes per row, R rows per thread sharing the x loads, S unit-splitting segments for tall-K matrices).
| shape (rows x K), Qwen4 tensor | config LG R TH S | time | GB/s |
|---|---|---|---|
| 12288 x 2048 (attn_qkv_gate) | 16 6 128 1 | 524-529 us | 50.6-50.8 (R=12: 53.2) |
| 248320 x 2048 (lm_head) | 16 6 128 1 | 10.03 ms | 53.9 |
| 8192 x 2048 | 16 6 128 1 | 361 us | 49.4 |
| 2048 x 4096 (ssm_out/attn_output) | 16 6 128 1 | 206 us | 43.3 |
| 8192 x 256 (hc_*_up) | 16 8 128 1 | 48 us | 46.1 |
| 260 x 8192 (hc_*_down_inject, 82 per token) | 16 4 64 4 (q8_0p_gemv_tk) | 47-53 us (was 99-119 us) | 41-49 |
| 512 x 2048 / 2048 x 512 (shared expert, one routed expert; ~1 MB) | 16 6 128 1 / 16 4 64 1 | 33-36 us / 30 us | 30-37 (launch-floor bound: batch the 8 experts of a token into one dispatch) |
Rows-per-thread R is the dominant knob (R=1: 24 GB/s -> R=6: 50 GB/s) because it multiplies loads in flight, as with Q4_K in round 1. The unit-planar Q8_0 GEMV is faster than the shipped Q4_K kernels (41-47 GB/s).
Engine impact: none yet (Qwen3-4B decode 17.30 tok/s, text md5 72bb5b4d unchanged with the 43-kernel image). Needed in the loader: repack Q8_0 tensors on upload (and a 16-byte alignment guarantee for weight and x pointers).

### MoE preparation, step 2: expert-indexed Q4_K GEMV (`q4k_moe_gemv`, port/native/gen_q4k_moe.py) — synthetic, measured
Batches the 8 selected experts of a token into ONE dispatch (ids read from a device int array; expert tensor [E][rows][K] addressed by id*stride; shared x for gate/up, per-slot x for down). GGML Q4_K blocks are used as stored (144 B = 9 aligned 16 B chunks, no repack). Harness `port/test/q4kmoe_test.c` (random blocks, double reference, 8 slots of 32 experts), sweep `scripts/q4m-sweep.sh`. All PASS (rel error ~1.8e-7), 0 GPU events.
| shape (per expert) | R | time per 8-expert dispatch | bytes | GB/s |
|---|---|---|---|---|
| gate/up 512 x 2048, shared x | 1 / 2 / 4 / 8 | 307 / 178 / 127 / 127 us | 4.72 MB | 15 / 26 / 37 / 37 |
| down 2048 x 512, per-slot x | 1 / 2 / 4 / 8 | 434 / 248 / 158-161 / 151 us | 4.72 MB | 11 / 19 / 30 / 31 |
Default R=4, TH=128 (TH 64/256 within 3%). Per token and layer: gate + up + down ~ 127+127+158 = 412 us -> 41 layers = 16.9 ms/token for the 0.667 GB of routed-expert weights (~39 GB/s overall), i.e. an expert pass is ~17 ms of a ~58-65 ms token. Next: fuse gate+up (same x) into one dispatch, then Q5_K (down in 30 layers, gate/up in 10: block 176 B = 11 x 16 B, aligned) and Q6_K (210 B blocks: needs repack) variants, router + top-8 kernel, 1 layer of Q8_0 experts.
Image is now 44 kernels (limit KUDA_MAX_KERNELS = 64 — budget it: Q5_K, Q6_K, Q8_0-indexed, router, topk, GatedDeltaNet, HC, QSA, PLE need ~15-20 more, so raise the limit in libkuda internal.h or split the image).
Qwen3-4B text md5 72bb5b4d unchanged with the 44-kernel image.

### MoE preparation, step 3: fused gate+up expert dispatch (`q4k_moe_gemv`, p9 = offset of the second matrix) — synthetic, measured
`gen_q4k_moe.py` now accepts a signed 16-byte-unit offset in p9: when non-zero, the same dispatch also computes a second matrix (ffn_up) located at P0 + p9*16 B with the same ids/x; outputs are [gate: nslots*rpe][up: nslots*rpe]. p9 = 0 keeps the single-matrix behaviour (regression-checked: 129.7 us gate/up shape, 161.2 us down shape, PASS). Requires gate and up of a layer to live in one allocation (offset < 32 GB).
Result (512 x 2048, 8 slots, 9.44 MB per dispatch): 248.6 us (38 GB/s) fused vs 2 x 129.7 = 259.5 us unfused -> only ~4% (about 0.4 ms/token over 41 layers). R/TH sweep for the fused dispatch: R4/TH64 249.7, R4/TH128 248.6, R4/TH256 252.7, R8/TH128 268.0, R8/TH64 272.4, R2/TH256 364.8 us. Conclusion: the 8-expert kernel is not launch-bound; it is limited by its own per-row work (scale decode + 16-lane structure), at 38 GB/s vs 41-47 for the dense Q4_K kernels. Further gain has to come from the kernel body, not from batching.
Mistake with GPU consequences (13 GPU fault/recovery events, dmesg 49 -> 62): my sweep launched R=6 and R=12 with rpe=512, which violates the kernel's `rpe % R == 0` requirement (row groups cross expert boundaries and write out of bounds). The GPU recovered (valid runs PASS afterwards, no further events). `q4kmoe_test` now refuses configs with rpe%R != 0, TH%16 != 0 or K%256 != 0 before launching. The shipped image/engine path is unaffected (Qwen3-4B does not use this kernel).

### MoE preparation, step 4: expert-indexed Q5_K (`q5k_moe_gemv`) + attempts to speed up the expert kernels — synthetic, measured
Model header facts (from the downloaded GGUF header, `moe/gguf_hdr.py --tensors`): routed experts per layer are [gate 2048x512x256, up 2048x512x256, down 512x2048x256]; layers 0-2: gate/up Q5_K, down Q6_K; layers 3-32 (+ most others): gate/up Q4_K, down Q5_K; layers 33-39: gate/up Q5_K, down Q6_K; layer 40 (MTP) larger. So Q5_K is the common down type and Q6_K appears in ~10 layers.
`gen_q4k_moe.py ... q5` (176-byte blocks = header, 2 qh chunks, 8 qs chunks, all 16-byte aligned, no repack) validated against the double reference (rel error 1.4-2.0e-7), 0 GPU events. 8 slots of 32 experts:
| kernel / shape | time | bytes | GB/s |
|---|---|---|---|
| q5k down 2048x512 per-slot x | 159 us | 5.77 MB | 36 |
| q5k gate/up 512x2048 shared x | 131 us | 5.77 MB | 44 |
| q5k fused gate+up (p9) | 263 us | 11.5 MB | 44 |
| q4k gate/up (for comparison) | 130 us | 4.72 MB | 36 |
Q5_K reads 22% more bytes than Q4_K in the same time, so the Q4_K expert kernel is NOT bandwidth-bound: its time is set by per-row work/latency (short loops: 4 block iterations per lane for K=2048, 1 for K=512).
Attempts that did not help (kept for the record):
- Pair kernel (generator option `pair`: each thread computes R rows of gate AND up, sharing the x loads): R4/TH128 261 us (q4) / 342 us (q5), R2/TH64 248, R2/TH128 253, R2/TH256 254, R1/TH128 368 us vs 249 us for the simple fused dispatch. Not in the image.
- Compile-time K with `[[unroll]]`ed block loop (GEN_K, K=2048): single 130 -> 169 us, fused 250 -> 363 us (image grew 0.70 -> 1.24 MB: register spills). Removed.
- Incident while testing the unroll experiment: `git checkout` of the generator discarded uncommitted pair-mode edits; they were re-applied from the same patch and the kernels re-verified (all PASS, identical timings). No GPU impact.
Fused gate+up (p9) stays the way to dispatch gate and up (-4%); the image is 45 kernels, Qwen3-4B decode unchanged (17.38 tok/s, 96 tokens, `--ctx 512`).

### MoE preparation, step 5: expert-indexed Q6_K (`q6k_moe_gemv`, unit-planar repack `port/q6k_repack.h`, generator `port/native/gen_q6k_moe.py`) — synthetic, measured
GGML Q6_K blocks (210 B) are not 16-byte aligned. Repack once at load time, in place, per unit of 8 blocks (1680 B = 105 x 16 B): d[8] | scales[8][16] | ql[8][128] (permuted so each of the 8 lanes owning a block finds its 16 ql bytes contiguous) | qh[8][64]. Same total size; the tensor's block count must be a multiple of 8 (true for all Qwen4 expert tensors); the expert stride is passed in blocks. Harness `port/test/q6kmoe_test.c` computes the double reference on the ORIGINAL layout and runs the repacked data through the GPU kernel.
Correct on the first run (rel error 1.1e-7, down shape 2048 x 512, 8 slots of 32 experts, 6.88 MB per dispatch), 0 GPU events:
| R / TH | 2/128 | 4/64 | 4/128 | 4/256 | 8/64 | **8/128** | 16/64, 16/128 |
|---|---|---|---|---|---|---|---|
| time | 331 us | 220 | 220 | 219 | 158 | **157 us (43.8 GB/s)** | 492-498 (register spill) |
Default is R=8 TH=128. For comparison Q5_K R=8 is slower than R=4 (down 180 vs 159 us, gate/up 186 vs 131 us), Q4_K R=8 is within 3% of R=4, so Q4_K and Q5_K stay at R=4. Image: 46 kernels (limit 64). Qwen3-4B decode with this image 17.32 tok/s (unchanged).
Expert pass estimate per token with the measured kernels (Qwen4: 41 layers; Q4_K gate/up fused 249 us + Q5_K down 159 us ~ 408 us in the common layer, Q5_K gate/up 263 + Q6_K down 157 in the 10 Q5/Q6 layers): about 16.7 ms/token, i.e. no real change from the 16.9 ms estimated in step 2. The per-kernel work, not the dispatch count, is the remaining limit.

### MoE preparation, step 6: router (`router_topk` + the existing F32 `gemv`) — synthetic, measured
Reference semantics (src/llama.cpp build_moe_ffn, qwen4exp): logits = ffn_gate_inp [2048 -> 256] (F32), SOFTMAX gating over all 256, top-8 by probability, weights = selected probs / max(sum, 6.1035e-5) (norm_w = true), scaled only if `expert_weights_scale` is not 0/1 (the GGUF has no such key -> no scaling); the shared expert has its own sigmoid gate (`ffn_gate_inp_shexp`, one F32 dot product per token).
`port/native/router_topk.comp` (hand-written native GLSL, 64 threads = one subgroup, no shared memory/barriers): softmax, top-n with ties to the lowest index, normalization, optional scale, writes int ids[n] + float weights[n] where `q4k_moe_gemv` & co read their ids. Checked against a double CPU reference computed from the same random W/x (E=256 K=2048 n=8 norm; norm off + scale 2.5; E=128 n=4; E=200 n=16): ids identical, max relative weight error 4.3e-7, PASS. Harness `port/test/router_test.c` (gemv -> router_topk chain).
Timing in the standalone harness (serial launches, includes the ~30 us launch floor): gemv 256 x 2048 36-76 us (varied between runs), router_topk 39 us. Rejected variants: shared-memory tree argmax (8 rounds x 8 barriers) 60 us; rank-by-scan with 256 shared reads per thread 108 us; the subgroup version above 39 us. Decision for later: a dedicated multi-row F32 router-logits kernel is worth trying (the stock warp-per-row gemv reads 2 MB at 26-55 GB/s).
Verification note: the board rebooted at 14:56 (uptime -s) between the Q6_K step and the router step - cause not determined (the previous boot's kernel log was not available to me); `dmesg` was unreadable until the user set kernel.dmesg_restrict=0, after which the current boot's log shows NO gpu fault/hangcheck entries (the only grep hit is the boot-time 'raid6 ... recovery' line), so the router runs (14:58-15:00) are clean. Image: 47 kernels.

### MoE step 7: hyper-connection mix/combine (qwen4exp) on REAL layer-0 weights
Math (read from `src/llama.cpp/src/models/qwen4exp.cpp` build_hc_mix/build_hc_combine, hc=4, E=2048, low rank 256; gamma already folded to 1+w): `xn[s] = rmsnorm(x[s]) * gamma[s]` per stream (eps 1e-6); `li = Wdi(260x8192 Q8_0) . xn_flat / hc`; `lo = silu(li[0:256])`, `inject = li[256:260]`; `gate = Wup(8192x256 Q8_0) . lo`; `mixed = mean_s xn[s]*sigmoid(gate[s])`; combine `out[s] = x[s] + block_out * 2*sigmoid(inject[s])`.
Kernels (native GLSL, `port/native/`): `hc_norm` (64 threads = 1 subgroup per stream, no barriers), `q8_0p_gemv_tk` (existing, 260 x 8192), `hc_gate_mix` (silu-on-load + 4 gate rows per output + sigmoid mix, 16 lanes per output), `hc_combine`. Image = 50 kernels. Test: `port/test/hc_test.c` (weights via `moe/ref/extract_weights.py`, inputs via `moe/tools/dump_tensors` dumps of llama.cpp CPU, fp64 reference in the harness).
Correctness vs fp64 reference from the same fp32 inputs (12 tokens): hc_norm 4.6e-6 abs (max 47.8), li 6.7e-5 (max 325), mixed 1.5e-6 (max 8.8), combine 2.0e-7 (max 0.10): PASS. 0 GPU events.
llama.cpp CPU is NOT a fp32 reference: it quantizes activations to Q8_0 before every Q8_0 matmul. Against its dump the exact math differs by up to 4.8e-1 in `mixed` (3.6% of max) and 7e-4 relative in `combine`; emulating the Q8_0 activation quantization in the double reference (`QACT=1 build-llama-cpu/bin/hc_ref ...`, `moe/ref/hc_ref.c`) brings that to 1.1e-4 / 6.9e-5, which confirms the math. Same situation as the Qwen3-4B check: KUDA is the more accurate side; later per-layer comparisons must use tolerances that account for this, or compare against an fp32 activation path.
Timing (GPU timestamps, 321 launches, weights ROTATED over 32 copies = cold, like successive layers): hc_gate_mix 118 us, q8_0p_gemv_tk 97 us (23 GB/s), hc_norm 17 us, hc_combine 7 us = ~240 us per mix, x 82 mixes per token = ~19.7 ms/token for HC alone (ideal at 50 GB/s for the 370 MB of HC weights: 7.4 ms). With the SAME weights launched repeatedly (cache-warm, how the earlier sweeps were measured) gemv_tk is 81 us and gate_mix 97 us; the earlier 47-53 us for 260x8192 was warm AND synthetic. LESSON: small-matrix timings must rotate weight copies; earlier small-kernel numbers (Q4K/Q5K/Q6K expert GEMVs, router) should be re-checked that way before they go into the per-token budget.

### MoE step 8: GatedDeltaNet decode step (qwen4exp, 30 layers) on REAL layer-0 weights
Math (read from qwen4exp.cpp build_layer_attn_linear + ggml CPU `gated_delta_net`/`ssm_conv`, heads: 16 k, 32 v, dim 128, conv kernel 4): fused projection `y = [qkv 8192 | z 4096 | beta_raw 32 | alpha 32]` (attn_qkv_gate rows then ssm_beta_alpha rows, ONE Q8_0 GEMV of 12352 x 2048); `beta = sigmoid(beta_raw)`, `g = softplus(alpha + dt) * a` (a already negative); depthwise causal conv over the 3 saved inputs + current (taps oldest first), silu; q,k l2-normalized per head as `x / sqrt(sum x^2 + 1e-6)` (== llama.cpp's rms_norm(eps/n) * 1/sqrt(n)); v head h uses q/k head `h % 16` (tiled); per v head, state M[128][128] (row j = v index, i contiguous): `M *= exp(g); d_j = (v_j - M[j].k) * beta; M[j] += d_j * k; out_j = (M[j].q) / sqrt(128)`; gated RMSNorm `out * rsqrt(mean(out^2)+eps) * ssm_norm * sigmoid(z)` (sigmoid, not silu); out projection ssm_out 2048 x 4096 Q8_0.
Kernels (native GLSL): `gdn_pre` (conv + silu + l2 norm + beta/g, in place, 65 workgroups of one subgroup), `gdn_delta` (rows independent: 512 workgroups, 8 lanes per state row, shuffle reductions), `gdn_post` (32 workgroups). Image = 53 kernels. Test `port/test/gdn_test.c` (reference `moe/ref/gdn_ref.c`, `GDN_OUT=` file; weights via moe/ref/extract_weights.py; dumps via moe/tools/dump_tensors).
Reference check: the fp64 reference with llama.cpp's Q8_0 activation quantization emulated (QACT=1) reproduces ALL 13 dumped intermediates of layer 0 (qkvz, beta/alpha, gate, conv, l2 q/k, attn_output, final_output, linear_attn_out, final state) to 1e-7 relative -> the algorithm is understood exactly. Without the emulation the difference to llama.cpp is 1e-3 relative (7e-3 on linear_attn_out), same effect as for the HC mix.
GPU vs fp64 (12 tokens decoded one by one from zero state, includes the recurrence): attn_output 2.7e-8 (max 0.074), linear_attn_out 9.6e-7 (max 3.9), final state 3.6e-7 (max 0.97): PASS, 0 GPU events.
Timing (GPU timestamps, weights rotated over 8 copies = cold): fused qkvz+ba GEMV 632 us (26.7 MB, 42 GB/s), ssm_out GEMV 284 us (8.9 MB, 31 GB/s), gdn_delta 94 us (2 MB state read + write, ~44 GB/s), gdn_pre 10 us, gdn_post 5 us = ~1.03 ms per GDN layer, x30 = ~31 ms/token. Together with HC (~19.7 ms) already ~50 ms of a ~65 ms ideal-bandwidth token: GEMV efficiency for Q8_0 (23-42 GB/s in these shapes) and the number of tiny dispatches are now the main levers.

### MoE step 9: QSA attention layers (11 of 41) for contexts <= 2048, on REAL layer-3 weights
Observation: `indexer.top_k` = 2048 cells, `compress_ratio` = 4 -> the QSA layers keep the top 512 blocks of 4 cells plus the tail. For n_kv <= 2048 every cell is selected, so the layer IS dense GQA (16 q heads, 2 kv heads, head dim 256, scale 1/16). The sparse selection (lightning indexer, pooled keys, top-k) is only needed beyond 2048 tokens and is NOT implemented yet.
Math (qwen4exp.cpp build_layer_attn): fused projection `[Wq 8192 (per head: q 256 | gate 256) | Wk 512 | Wv 512]`; per-head RMS norm of q and k (eps 1e-6, weights attn_q_norm / attn_k_norm); IMRoPE of text = plain NEOX pairs (i, i+32) on the first 64 of 256 dims, theta_i = pos * 1e7^(-i/32); attention over all cached cells; output * sigmoid(gate); Wo 4096 -> 2048. fp64 reference `moe/ref/qsa_ref.c`: with llama.cpp's Q8_0 activation quantization emulated, Qcur/Kcur after rope match its dump to 2-3e-7 relative; attn_pregate differs 4e-4 because llama.cpp stores K/V in f16 (KUDA keeps f32).
Kernels: `qsa_prep` (norm + rope of q and k, K/V cache append, 20 workgroups, rope from a host-built cos/sin table: computing theta in fp32 on the GPU gave 3e-4 absolute error at pos 2047, the table gives 5e-7), `qsa_gate` (sigmoid gate multiply), the existing `attention_decode_gqa` (generic in heads/kv heads/head dim), the stock Q8_0 GEMVs. Image = 55 kernels. Test `port/test/qsa_test.c`: layer 3 over 12 tokens vs fp64 reference 5.8e-7 abs (max 2.17): PASS; rope/prep precision at pos 1, 300, 1999, 2047: 3-5e-7: PASS; 0 GPU events.
Timing (cold weights, context 1024): fused QKV GEMV (9216 x 2048, 17.8+1.1+1.1 MB) 436 us (~46 GB/s), Wo GEMV 227 us (39 GB/s), qsa_prep 5 us, qsa_gate 4 us, **attention_decode_gqa 1137 us** (16 workgroups only, one per q head, serial over positions): ~1.8 ms per QSA layer at ctx 1024, 11 layers = ~20 ms/token, growing linearly with context. The attention kernel is the first thing to replace (split positions across workgroups, flash-decode style).

### MoE step 10: MoE FFN block (router + 8 routed experts + gated shared expert) on REAL layer weights
Math (qwen4exp.cpp build_layer_ffn, llama-graph.cpp build_moe_ffn): router logits = F32 W[256x2048] . x, softmax, top-8 (ties to lowest index), weights / max(sum, 6.1e-5), no extra scale (expert_weights_scale unset); expert i: `down_i( silu(gate_i . x) * (up_i . x) )`; out = sum_i w_i * expert_i + sigmoid(gate_shexp . x) * shexp(x), shexp = Q8_0 gate/up/down of width 512.
Chain (8 dispatches): `gemv` F32 over 257 rows (router rows + the shared-expert gate row), `router_topk`, `q?k_moe_gemv` gate+up in ONE fused dispatch (gate|up contiguous, matrix stride in p9), `q8_0p_gemv` shared gate+up (1024 rows), `moe_act` (silu*up, router weight folded in because down is linear, slot 8 = shared expert), `q?k_moe_gemv` down (per-slot x), `q8_0p_gemv` shared down (output into slot 8), `moe_combine` (sum of 8 slots + sigmoid(gate) * slot 8). Image = 57 kernels.
Reference: `moe/ref/moe_ref.c` (fp64, dequantizes the raw GGUF bytes of Q4_K/Q5_K/Q6_K/Q8_0 rows; MOE_OUT file): the expert id sets and the router logits (3.9e-7 rel) match llama.cpp's dump exactly; the FFN outputs differ from llama.cpp by 6e-3 (layer 0) / 1.6e-2 (layer 3) relative because llama.cpp quantizes the activation to Q8_K/Q8_0 before the k-quant dots.
GPU vs fp64 (12 tokens each): layer 0 (Q5_K gate/up, Q6_K down): ids identical, weights 5e-8, ffn out max|d| 2.9e-7 (max 2.0): PASS; layer 3 (Q4_K gate/up, Q5_K down): ids identical, weights 6e-8, ffn out 5e-8 (max 0.17): PASS. 0 GPU events. Test `port/test/moe_test.c`.
Timing, layer 3, the SAME 8 experts every launch (cache-warm, so a lower bound): gate+up fused 370 us (9.4 MB, 25 GB/s), down 247 us, shared gate+up 90 us, shared down 49 us, router gemv 59 us, router_topk 28 us, moe_act 6 us, moe_combine 5 us = ~850 us per MoE layer, x40 = ~34 ms/token (layer 40 is the MTP block, not run).
MEMORY BUDGET (important): file 38.57 GB = PLE table 14.08 GB (host only: 16 rows of 128 gathered per token) + experts 21.35 GB + everything else 3.14 GB. Device budget is 22.79 GiB (24.47 GB) -> dense + experts = 24.5 GB do NOT fit with KV/state/activations. Plan: keep dense + most layers' experts resident; stream the experts of the last few layers (8 selected experts x 3 matrices = ~17-19 MB per layer per token) from the page cache through a staging buffer after a host sync (~2-3 ms per streamed layer).

### MoE step 11: full 40-layer qwen4exp decode on KUDA/Vulkan (`moe/engine/q4e.c`), all layers resident
Engine: GGUF mmap parser, per-layer weight upload (Q8_0 unit-planar, Q6_K repack, Q4_K/Q5_K/Q6_K expert GEMVs), HC mix/combine, GDN / QSA (dense GQA, ctx <= 2048), router + 8 experts + gated shared expert, PLE at layer 1 on the host (n-gram rows gathered from the mmap'd 14 GB Q5_0 table), final HC head + lm_head, CPU argmax. Prompt tokens run one by one through the decode path. The MTP layer 40 is not run.
Memory: with `--cap-gb 22.0` all 40 layers fit on the device (21.59 GiB, load 255 s); `--cap-gb 19.5` streamed the last 4 layers' experts from the mmap and was 4x slower in decode (2.88 tok/s, 66% of the time in the per-token expert copies). Device memory is system RAM, so after the run `free` still shows 22 GiB free; PLE is not loaded into RAM.
Correctness vs the llama.cpp CPU dump (prompt "Count from 1 to 30 separated by commas.", 12 ids): top-1 of the last prompt token = 271 on both sides, logits max|d| 1.46 (max 19.8). Residual after attention matches the dump through layers 0..39 with 0.4-1.6% relative noise per layer (llama.cpp quantizes activations to Q8_0, KUDA does not; the fp64 + Q8-activation emulation reproduced llama.cpp to 1e-7 in steps 7-10). Greedy continuation is `1, 2, 3, 4, ...` digit by digit (ids 16 11 220 17 11 220 ... 24 11 220 16 15 ...), identical on the cap-19.5 and cap-22 runs. NOTE: the first full run looked broken only because the reference dump for layer 39 and for the logits contains the LAST prompt token only (llama.cpp prunes the last layer to the output rows); the check indexed it per token and read out of bounds (garbage, then a SIGSEGV). Fixed: layer 39 and logits are compared at the last prompt token only.
Speed (no --check, 12-token prompt, 32 generated tokens, 0 gpu fault/hangcheck events): prefill 12.01 tok/s (0.999 s), decode 11.46 tok/s (2.793 s). Reference llama.cpp CPU (-t 8): prefill 13.97 tok/s, decode 5.85 tok/s. The measured 87 ms/token is about the sum of the per-kernel timings of steps 7-10 (HC ~20 ms, GDN ~31 ms, QSA, MoE FFN ~34 ms), so the n-gram lookup is not a visible cost.

### MoE step 12: why prefill was slow, and batched prefill on int8 dot products
Why the first prefill (12.0 tok/s, 0.999 s for 12 tokens) was slow: the 12 prompt tokens went through the single-token decode path one by one, so every token re-read ALL dense weights (about 2.5 GB: GDN/QSA projections, HC down/up, shared experts, router, lm_head ~0.5 GB) plus its own 8 experts per layer (0.67 GB). Decode and "prefill" therefore cost the same 87 ms/token and both are bound by DRAM (35-55 GB/s per kernel, ~3.2 GB per token). A real prefill has to read the dense weights once per batch of tokens.
GPU facts measured here: fp32 FMA peak of the Adreno 690 (Turnip) is 1232 GFLOP/s (microbenchmark, 8 independent vec4 FMA chains). fp32-activation multi-token Q8_0 GEMMs (register-tiled, and LDS-staged x, gen_q8_0m.py / gen_q8_0t.py) only reached 130-190 GFLOP/s (about 14% of peak) whatever R/NT/TH were tried: per weight the int8->float conversion, the scale and the x loads cost more than the FMAs. Turnip exposes VK_KHR_shader_integer_dot_product with ACCELERATED packed 4x8 signed-x-unsigned dot (OpSUDot): activations are quantized to int8 per 32 block (what llama.cpp does), weights are XORed with 0x80 to unsigned inside the shader, sum(w*x) = sum((w+128)*x) - 128*sum(x). New kernels: `q8_quant` (fp32 -> 88-word units: 256 int8, 8 block scales, 16 chunk sums) and `q8_0p_gemm_i8` (gen_q8_0d.py; R=4 rows per lane group x NT=16 tokens, 64 threads). Test port/test/q8i8_test.c, rows 12352 K 2048 (the GDN qkvz matrix), 16 tokens: 1283 us per launch = 631 GFLOP/s, vs 540 us for ONE token with the memory-bound GEMV (49 GB/s), i.e. 6.7x less time per token; result equals a host reference using the same activation quantization to 7e-6 (3.3e-3 of max|y| away from the fp32-activation result, the usual Q8 noise).
The backend now enables VK_KHR_shader_integer_dot_product when the driver has it. WARNING from this session: one submit of 3000 back-to-back 2.6 ms kernels (7.8 s) made the msm hangcheck fire (gpu lockup, recover; dmesg 'hangcheck' count 0 -> 4); keep timing batches under ~0.5 s of GPU time.
Engine (moe/engine/q4e.c): `step_batch` runs up to 16 prompt tokens per pass: HC down, qkvz/qkv, ssm_out/attn_out, shared-expert gate/up/down are int8 GEMMs over the whole batch (weights read once), the recurrent / per-token kernels (HC norm, gate_mix, GDN, attention, router, routed experts, combines) still launch once per token on per-token views of batched buffers. `--nobatch` keeps the old path. Validation with --check (12 prompt tokens, all 40 layers): top-1 of the last token 271 = llama.cpp, logits max|d| 1.41 (max 19.8) (the old path: 1.46); per-layer residual errors have the same size as before; generated digits identical.
Speed (12-token prompt, 32 generated, no check/profile): prefill 20.12 tok/s (0.596 s) vs 12.01 tok/s before; decode 11.36 tok/s (unchanged, still the GEMV path). Prefill is now dominated by the routed experts (about 38%: with only 12x8 expert picks over 256 experts there is no weight sharing between tokens), then the per-token hc_gate_mix (2.2 MB of weights read again per token), router and gdn_delta launches.

### MoE step 13: expert-grouped int8 prefill, batched GDN/router/HC-up, fast loader
New prefill kernels: `moe_bucket` (groups the batch's (token, slot) picks by expert), `moe_q4_gu_i8` / `moe_q5_gu_i8` / `moe_q5_dn_i8` / `moe_q6_dn_i8` (gen_moe_i8.py: per-expert int8-dot GEMM over all tokens that picked that expert, weights read once per expert instead of once per pick), `router_b` (router over up to 16 tokens), `gdn_pre_b` / `gdn_delta_b` (whole batch in one launch, recurrence inside), `hc_mix_out` (HC up-projection as an int8 GEMM + elementwise mix). BMAX 16 -> 64.
Validation (40 layers, 12-token prompt, --check vs llama.cpp dumps): top-1 271 = llama.cpp, logits max|d| 1.452 (max 19.8), per-layer residuals as before, generated digits identical (logs/moe/q4e-c1.log, q4e-load2.log). `--cmp L` compares grouped vs per-slot expert outputs on one layer.
Speed: 128-token prompt, 40 layers: prefill 41.2 tok/s (3.107 s; logs/moe/q4e-c2.log) vs 20.1 tok/s for 12 tokens at step 12; 10 layers: 108.9 tok/s. The decode figure in q4e-c2.log (3.69 tok/s) was taken while ~8 GiB of leaked GPU memory had pushed the desktop to swap (see LOG.md) and is not valid.
Loader: 21.7 s for 21.6 GiB (was 205-285 s), see LOG.md.

### MoE step 14: Q8_0 GEMV re-tuned for the decode shapes (split rows into 4 unit segments)
Sweep (port/native/gen_q8_0p.py "LG R TH S", synthetic data, scripts/q8-sweep.sh) on every decode shape. Old default `16 6 128 1` (48 rows/workgroup) vs new `16 8 128 4`:
2048x4096 (ssm_out/attn_out) 278 -> 203 us (32 -> 44 GB/s); 12416x2048 (qkvz) 629 -> 524 us; 9216x2048 (QSA qkv) 471 -> 403 us; 1024x2048 (shared gate/up) 117 -> 88 us; 248320x2048 (lm_head) 10.08 -> 9.19 ms (58.8 GB/s, best on this board).
More workgroups with fewer rows per thread were SLOWER (R=1/2: 23-29 GB/s): the limit is loads in flight per thread, not occupancy. K=512 (shared down, 2 units per row) prefers S=2: new kernel `q8_0p_gemv_s2` (`16 8 128 2`, 62 -> 55 us), the engine picks it for K <= 1024. HC down-inject (`q8_0p_gemv_tk`, 260x8192): current `16 4 64 4` stays best of 7.
In the engine (28 layers, --nobatch, KUDA_VK_PROF, logs/moe/step14/): qkvz 539 -> 475 us, lm_head 10.17 -> 9.25 ms, out-proj 242 -> 214 us, QSA qkv 409 -> 359 us, shared gate/up 68 -> 52 us, shared down 36 -> 32 us; summed kernel time 2555 -> 2393 ms (-6.4%). Plain decode tok/s on 28 layers was noisy (old 15.62/15.74, new 15.73/16.70).
Numerics: batched prefill only uses GEMV for the PLE key/value projections; per-layer residual errors vs llama.cpp at token 11 keep the same size (layer 12: 9.66e-2 -> 8.11e-2, layer 27: 1.05 -> 1.17, max 8.0). Full 40-layer logits/top-1 check NOT yet run with this image (needs a reboot to clear the 8 GiB GPU-memory leak, see LOG.md).
Negative: expert GEMV `8 64` (Q4MCFG/Q5MCFG) looked better in the unfused synthetic test (gate/up 199 -> 168 us) but the engine run died with VK_ERROR_DEVICE_LOST (logs/moe/step14/prof-28l-expert-8x64-devicelost.log); synthetic fused q4 / q5 tests then all PASSed and were not faster, cause unknown (dmesg not readable after the reboot). Kept `4 128`.
Caveat: since the reboot dmesg is restricted again, so the gpu_events=0 printed by the sweep scripts in this step are NOT evidence (the count reads 0 silently).

### MoE step 15: expert-indexed Q8_0 GEMV (for the MTP block's experts)
`q8_0p_moe_gemv` (port/native/gen_q8_0p_moe.py, config `16 8 128 4`, 16 rows/workgroup, same ABI as `q4k_moe_gemv`, unit-planar weights). Synthetic test port/test/q8moe_test.c vs a double CPU reference: fused gate+up with shared x (8 and 1 slots, 32 and 256 experts), unfused shared x, and down with per-slot x (8 and 3 slots): all PASS, relative error <= 1.4e-7. Speed NOT recorded (llama.cpp was generating the reference replies at the same time). Not used by the engine yet.
First attempt failed all cases (outputs zero): the generator emitted a `q8b_rows_per_group` tag, and the Vulkan backend then derives the group count from a rows parameter this record does not have, dispatching 1 group.

### MoE step 16: quality baseline - the engine FAILS the pre-registered gate; batched verify is too slow for MTP as designed
Full 40 layers, base = llama.cpp CPU (Q4 model, --no-repack), 3 chunks x n_ctx 512, 765 positions, chat-style corpus moe/quality/corpus.txt (logs/moe/quality/q4e-full-kld.log). The corpus is tokenized without special-token parsing (llama-perplexity), so chat markers are plain text.
| engine path | mean KLD (gate <= 0.005) | same top-1 (gate >= 98 %) | PPL ratio (gate 0.99..1.01) | max KLD |
|---|---|---|---|---|
| batched prefill (int8 GEMM) | 0.0166 FAIL | 95.43 % FAIL | 1.0063 pass | 0.61 |
| decode (fp32-activation GEMV) | 0.0206 FAIL | 94.51 % FAIL | 1.0033 pass | 2.52 |
Per PROTOCOL.md no further speed change is made until the cause is known. Cause not yet known: llama.cpp rounds activations to int8, our decode path does not; an exact-arithmetic reference is being built to decide.
Decode on the full model with the step-14 GEMVs: 12.0 tok/s (32 tokens), median step 82.2 ms.
Batched pass of B tokens incl. lm_head at every position (`q4e --bbench`): B=1 155.8 ms (1.90 decode steps), B=2 196.9 (2.40), B=3 229.1 (2.79), B=4 265.8 (3.24), B=8 396.6 (4.83). So verifying 2 tokens costs more than 2 decode steps: MTP on top of the current batched path would be SLOWER than plain decode. It needs dedicated 2-3 vector kernels first (target: verify(2) <= 1.4 decode steps).
Leak: after this run about 15 GiB of shmem stayed allocated (was 8 GiB after the step-13 run).
Bug in this run: --kld overwrote the --ids tokens, so the 32 generated tokens and --bbench ran on corpus text (fixed afterwards; timings unaffected).

### MoE step 17: exact-arithmetic reference - llama.cpp Q4 itself fails the gate against it
Reference: the same Q4 weights expanded to F16 (llama-quantize --allow-requantize F16, 107 GB temporary file, deleted afterwards) run by llama.cpp CPU, so activations are not rounded to int8. Same corpus, n_ctx 512, 3 chunks; saved logits logs/moe/quality/kld-exact-512.bin (380 MB, not in git). F16 itself rounds weights/activations at ~5e-4 relative, so "exact" is approximate at that level.
| model | PPL | vs exact: mean KLD | same top-1 |
|---|---|---|---|
| exact (F16 expansion) | 2.2660 | - | - |
| llama.cpp CPU Q4 | 2.2793 | 0.0183 | 95.16 % |
(logs/moe/quality/llama-q4-vs-exact.log.) The gate's limits (KLD <= 0.005, top-1 >= 98 %) are tighter than llama.cpp's own distance from exact arithmetic, so "differs from llama.cpp by 0.017-0.021" (step 16) does not show an engine fault. PPL of our paths: decode 2.2869, prefill 2.2938. Our engine's KLD against the exact reference is NOT measured yet (needs a reboot: leaked GPU memory).

### MoE step 18: engine vs the exact-arithmetic reference
Full 40 layers after a reboot, same corpus and positions as steps 16-17 (765 positions), engine at commit aaca1d7 (logs/moe/quality/q4e-vs-exact.log).
| model / path | vs exact: mean KLD | same top-1 | PPL / PPL exact | max KLD |
|---|---|---|---|---|
| KUDA decode (fp32-activation GEMV) | 0.0073 | 98.04 % | 1.0092 | 0.20 |
| KUDA batched prefill (int8 GEMM) | 0.0180 | 95.29 % | 1.0122 | 1.29 |
| llama.cpp CPU Q4 (step 17) | 0.0183 | 95.16 % | 1.0059 | - |
- Decode is closer to exact than llama.cpp Q4 on KLD and top-1. Prefill matches llama.cpp Q4 on KLD and top-1 (no error bars computed), with a higher PPL ratio.
- The int8-activation path is the larger error source in our engine. A multi-vector MTP verify kernel should therefore keep fp32 activations, as decode does.
- Against exact, with the PROTOCOL.md limits unchanged: decode fails only KLD (0.0073 > 0.005); prefill fails KLD, top-1 and PPL ratio. The gate itself (base = llama.cpp) is unchanged.
- The llama.cpp-based rows reproduce step 16 exactly (0.0166 / 0.0206).
- Same run: decode 12.23 tok/s (32 tokens); prefill of the 12-token prompt 29.2 tok/s (after the KLD passes, so warm); lowest MemAvailable 4.14 GiB. Generated ids are the expected counting sequence.
- After exit MemAvailable was 24.0 GiB (26.45 before the run), Shmem 3.3 GiB: the large leak of steps 13 and 16 did not recur this time. Cause of the difference unknown.

### MoE step 19: 2-vector decode GEMV, and what MTP would gain with it (2026-12-07)
Decode profile, 16 layers, 33 steps (logs/moe/q4e-decode-prof-16l.log): 36.7 ms of kernel time per step, 21.9 tok/s wall. Dense Q8_0 GEMVs 59 % (lm_head alone 9.2 ms), routed experts 21 %, hc_gate_mix 7 %, hc down_inject 5 %. (The engine's RAM check now scales its need with --layers; it asked for the 40-layer amount before.)
`q8_0p_gemv_v2` (gen_q8_0p.py NV=2, config `16 8 128 4 2`): weights read once for two fp32 vectors. Synthetic data, GPU timestamps, 3 repeats, clocks not pinned:
| rows x K | 1 vector, us | 2 vectors, us | median ratio |
|---|---|---|---|
| 248320 x 2048 (lm_head) | 9787 / 10006 / 10420 | 12202 / 11390 / 11537 | 1.14 |
| 12352 x 2048 | 549 / 530 / 552 | 669 / 663 / 584 | 1.22 |
| 9216 x 2048 | 401 / 420 / 418 | 507 / 528 / 455 | 1.25 |
| 2048 x 4096 | 233 / 216 / 209 | 284 / 263 / 251 | 1.22 |
| 260 x 8192 (`16 4 64 4 2` vs _tk) | 90 / 109 / 89 | 153 / 164 / 132 | 1.50 |
Both vectors are bit-identical to the 1-vector kernel (same S = 4 reduction; S = 2 is not). One earlier run of config `16 4 128 4 2` on 12352 x 2048 printed no timing; the rerun passed; cause unknown.
Estimate of MTP (draft 1) on the 40-layer model, scaled from the profile, NOT measured end to end: step 78 ms kernel time; verify(2) 121 ms = 1.56 steps (misses the 1.4 target; routed experts and small ops assumed to cost 2x); draft about 12 ms; cycle about 137 ms for 1 + p tokens. Against 12.2 tok/s: p = 0.955 -> +17 %, p = 0.8 -> +7 %, break-even p = 0.68. The only acceptance measured is p = 0.955 on one short code prompt (66 drafts, llama.cpp); the agent and Chinese runs produced no result.
Slower-than-bandwidth decode kernels, the alternative target: routed experts 29-34 GB/s, hc_gate_mix about 29 GB/s, against 56-58 GB/s for the large Q8_0 GEMVs.

### MoE step 20: faster routed-expert GEMVs and hc_gate_mix (2026-12-07)
Cause found in the compiled ISA (IR3_SHADER_DEBUG=disasm): the expert kernels were limited by instructions per weight, not DRAM. Q4_K and Q5_K took nearly the same time although Q5_K has 22 % more bytes. The x vector was reloaded for only 4 rows per thread, and the 6-bit scale decode indexed bytes at run time, which compiles to compare/select chains with divergent branches.
Changes (gen_q4k_moe.py): branch-free scale decode (all 4 scales of a lane's half built as one 32-bit word); new option `bpN` = 8*N lanes per row, so a thread can cover 8 rows without cutting the thread count. Gate+up (K 2048) uses `8 64 bp4`. Down (K 512, only 2 blocks per row) gets its own kernels `q4k_moe_dn` / `q5k_moe_dn` with `8 128 bp2`. The image now has 35 kernels. Tried and dropped: building weights as float bits 1+v/16 instead of int->float conversion (within noise), Q6_K down with the same changes (no gain, 165 us; reverted).
hc_gate_mix: silu(li/hc) is now computed once per workgroup in shared memory (it was 16 exp per thread), and each 16-lane group computes 2 outputs (HGM_R 2, E/8 workgroups).
Synthetic timing (scripts/moe-gemv-bench.sh, 3000 launches so the ondemand GPU clock reaches 690 MHz; port/test/hcgm_test.c), all PASS vs a double reference:
| kernel | before, us | after, us | after, GB/s |
|---|---|---|---|
| Q4_K gate+up, 8 experts | 256 | 176 | 53.6 |
| Q5_K gate+up | 267 | 196 | 58.8 |
| Q4_K down | 170 | 111 | 42.5 |
| Q5_K down | 166 | 113 | 50.9 |
| hc_gate_mix | 65 | 43 | 52 |
New hc_gate_mix output is BIT-IDENTICAL to the old kernel (cmp, 2048 outputs). The batched prefill path uses none of the changed expert kernels, so prefill numerics are unchanged; prefill KLD was not re-run.
Engine, 16 layers, 32 decode steps (logs/moe/q4e-decode-prof-16l-s20.log vs step 19): decode 21.94 -> 24.80 tok/s (+13 %); sum of kernel time 1210 -> 1128 ms. In the engine: Q4_K gate+up 275 -> 195 us, Q5_K down 196 -> 151 us, hc_gate_mix 78 -> 48 us. Generated ids identical to step 19.
Quality, full 40 layers, decode path vs exact (logs/moe/quality/q4e-vs-exact-s20-decode.log): mean KLD 0.007264, top-1 98.039 %, PPL ratio 1.00920, max KLD 0.1967. Step 18 was 0.0073 / 98.04 % / 1.0092 / 0.20. Passes both gates.
That run streamed 3 expert layers from host (--cap-gb 20.5). About 3.4 GiB of GPU memory was stuck before the run (an earlier device-lost during the ISA dump; unevictable shmem), so the guard refused the normal 21.8 GiB. Its decode figure, 12.70 tok/s, includes host streaming and is NOT a clean 40-layer number (step 18: 12.23 tok/s without streaming). After the run, unevictable memory was 5.1 GiB; a reboot is needed before a clean full-model speed run.

### MoE step 21: clean full-model numbers after step 20, and MTP draft acceptance on agent / Chinese prompts (2026-12-07)
After a reboot (MemAvailable 26.40 GiB, nothing streamed), 40 layers, logs/moe/quality/q4e-vs-exact-s20.log:
| path vs exact F16 | mean KLD | top-1 | PPL ratio | max KLD |
|---|---|---|---|---|
| decode (per-token GEMV) | 0.007264 | 98.039 % | 1.00920 | 0.1967 |
| batched prefill (int8 GEMM) | 0.017958 | 95.294 % | 1.01224 | 1.2896 |
Both equal step 18 to the printed digits, so both gates pass. Decode 14.03 tok/s over 32 tokens (step 18: 12.23 tok/s, so +14.7 %). Prefill of the 12-token prompt 26.29 tok/s (step 18: 29.2 tok/s on the same path, which step 20 did not change numerically; one sample each, warm after the KLD passes). Generated ids are the expected counting sequence. After exit about 5 GiB stayed unevictable again (the driver leak), so only one full run fits per boot.
Synthetic Q8_0 GEMV, system-cache check: q8gemv_test now takes env ROT=n (time over n weight copies). 2048 x 4096: 170 us hot, 177 us over 8 copies; 1024 x 2048: 48 / 54 us; 12352 x 2048: 479 / 483 us. So the SoC cache explains little of the engine's 218 us for 2048 x 4096 (logs/moe/q4e-decode-prof-16l-s20.log); cause not found. Config sweep for that shape and 1024 x 2048 (scripts/q8-sweep.sh, now 3000 launches): no config better than the current `16 8 128 4` by more than 2 %.
MTP draft acceptance, llama.cpp CPU `llama-speculative-simple --spec-type draft-mtp --spec-draft-n-max 1 --temp 0 -n 128 --no-repack` (the earlier agent/zh runs had been killed by the RAM guard):
| prompt | drafted | accepted | rate |
|---|---|---|---|
| code (step 19) | 66 | 63 | 95.5 % |
| agent (logs/moe/mtp/llama-spec-agent-d1.log) | 73 | 56 | 76.7 % |
| zh (logs/moe/mtp/llama-spec-zh-d1.log) | 71 | 58 | 81.7 % |
Updated estimate with the step 19 model, NOT measured: decode step 71.3 ms (14.03 tok/s), draft 12 ms, verify of 2 tokens 1.50-1.56 decode steps (1.56 was step 19's figure; cheaper experts should lower it a little). Speed = (1 + p) / (verify + draft): +2 to +6 % at p = 76.7 %, +5 to +9 % at 81.7 %, +13 to +17 % at 95.5 %. Greedy only; sampling at temperature > 0 usually accepts less.

### MoE step 22: where the remaining decode time goes, gdn_delta, GPU argmax, and a GPU-memory leak ledger (2026-12-07)
Crash: the board froze at 08:09:28 (boot -1 ended without shutdown; last journal lines are gnome-shell monitor assertions; no OOM message in the user journal; kernel log not readable without the adm group). At that time about 5.7 GiB of GPU memory was held as "Unevictable" after the step-21 full run. Cause not proven.
New safety wrapper scripts/gpu-run.sh for every GPU program: refuses to start when Unevictable > 2.5 GiB (reboot needed), runs under memguard-run.sh, and appends the Unevictable growth of each run to logs/moe/gpu-leak.log. This boot: 53 GPU runs (kernel tests, 5- and 16-layer engine runs) leaked 0.00-0.08 GiB each; the one full 40-layer run leaked 7.67 GiB (0.60 -> 8.27). It is also the only run that drives MemAvailable down to about 4 GiB, so the leak may be triggered by memory pressure (hypothesis, test next boot with --cap-gb so the full model runs with more free RAM).
Engine kernel bench (q4e --kbench L, env KBENCH_PHASE, 3000 launches on the real loaded weights, 5 layers): the 2048 x 4096 out-projection takes 169 us alone (171 us rotating over 4 layers' weights) but 228 us right after gdn_delta (218 us in the decode profile). gdn_delta updates 2 MB of fp32 state per layer; its write-back drains during the next kernel. The HC down-inject (260 x 8192) takes 45 us with hot weights, 56 us cold, 60 us in decode: mostly cold weights. Expert kernels on real cold weights match decode within 3 % (Q4_K gate+up 190 us, Q5_K down 146 us). Re-sweeps on real weights found nothing better than the current configs for Q5_K down (8 configs), Q6_K down (5) and the down-inject (7).
gdn_delta: each 8-lane group now handles GD_R = 4 state rows (more loads in flight), 128 workgroups. Chain gdn_delta + gdn_post + out-projection on real weights: gdn_delta 87 -> 61 us (GD_R 8 is worse: 110 us).
GPU argmax (port/native/argmax.comp, 2 launches, lowest index on ties like the host loop): the decode loop reads back 4 bytes instead of 1 MB of logits and skips the 0.84 ms host scan. Q4E_ARGMAX_CHECK=1 compared it with the host argmax at every step: 32/32 equal. Logits are still read back for KLD and when the caller asks for them.
Host time per decode step (new "host per step" line): PLE on the CPU 0.6-1.1 ms plus its sync, argmax 0.84 ms (now gone). KUDA_VK_PROF itself slows decode by about 15 % (16 layers: 24.8 tok/s with it, 28.4 without), so wall-clock rates from profiled runs are pessimistic.
16 layers, no profiler: 28.40 -> 28.78 tok/s, ids identical to step 19. Full 40 layers (logs/moe/quality/q4e-vs-exact-s22.log): decode 14.16 tok/s (step 21: 14.03), prefill 12 tokens 25.39 tok/s; KLD vs exact unchanged on both paths: decode 0.007264 / 98.039 %, prefill 0.017958 / 95.294 %.

### MoE step 23: MTP (draft 1, greedy) in the engine - +11 % decode on the full model, output ids identical (2026-12-07)
Crash logs (readable now via group adm): the 08:09:29 freeze has no OOM and no GPU fault; its last kernel line is the only `msm_dp_panel_read_sink_caps: panel edid read failed` in all boots, 1 s after gnome-shell monitor assertions, so a display (DP) reconnect is the most likely trigger (not proven). The 07:40 GPU faults + hangcheck recover came from a bad q4kmoe_test tuning config; 2026-12-06 22:52 was real RAM exhaustion (page allocation failures).
Design (moe/engine/q4e.c, same protocol as llama.cpp `draft-mtp`): the MTP block (blk.40: QSA layer with Q8_0 experts, `q8_0p_moe_gemv`) runs at position n+1 on [enorm(embed(cur)); hnorm(h_n) per stream] -> eh_proj, its own hc head and the shared lm_head -> draft d. Verify runs [cur, d] at n+1, n+2 through every layer in decode order (`step2`): dense GEMVs read the weights once for both tokens (`q8_0p_gemv_v2`), everything else per token. Accepted (target's token after cur == d): 2 tokens + an MTP catch-up cell for (d, h_{n+1}); rejected: 1 token. Undo of the rejected token: GDN recurrent state and conv state are double-buffered (gdn_delta / gdn_pre got read/write offsets p6/p5; 0/0 = in place as before), token A reads half cur and writes the other, B reads that and writes cur, so a rejection only flips cur. QSA KV cells and the PLE history ring are rewritten in order. The MTP KV holds every prompt position (catch-up after prefill, 0.09-0.14 s).
Checks: plain decode with the changed GDN kernels gives the step-22 ids (16 layers, 32 tokens). 16 layers, KLD vs exact over one chunk: decode path and verify path (`--kld-v2`) print identical numbers to every digit (mean KLD 10.474384, PPL 63475.0287; 16 layers is not a quality figure, only a bit-identity check). Full-model KLD of the verify path NOT run; the verify path produces the plain-decode ids (below).
Full 40 layers + MTP block, `q4e --mtp --prompts moe/quality/prompts/mtp-prompts.ids --gen 128` (logs/moe/mtp/q4e-40l-prompts.log; batched prefill, then plain decode, then MTP decode of the same prompt):
| prompt | plain tok/s | MTP tok/s | speed-up | acceptance | ids |
|---|---|---|---|---|---|
| agent (60 tokens) | 13.33 | 14.42 | 1.082 | 75.3 % (55/73) | identical |
| zh (37 tokens) | 13.40 | 15.08 | 1.125 | 82.9 % (58/70) | identical |
| code (51 tokens) | 13.38 | 15.13 | 1.131 | 87.0 % (60/69) | identical |
| all | 13.37 | 14.87 | 1.112 | 81.6 % | |
Per cycle: draft 13.9-14.1 ms (lm_head 9.2 ms of it), verify 107-108 ms = 1.44 plain steps (74.8 ms here). Acceptance is close to llama.cpp's (agent 76.7 %, zh 81.7 %, code 95.5 % on a shorter run). Plain decode here is 13.4 tok/s vs 14.16 in step 22: longer prompts (37-60 tokens) and 128 generated tokens; not investigated.
Memory: device 22.53 GiB (+0.86 GiB for blk.40); lowest MemAvailable 2.78 GiB (start check needed Q4E_MARGIN_GB=2). GPU-memory leak again after the full run: Unevictable 1.03 -> 5.83 GiB.

### MoE step 24: cheaper MTP verify, draft-confidence gate, verify-path quality on the full model (2026-12-07)
Changes (all bit-identical to the per-token decode arithmetic; checked by `--kld-v2` on 16 layers, one chunk: mean KLD 10.474384 and PPL 63475.0287, the same digits as plain decode, after each change):
- `argmax.comp` also returns the softmax probability of the chosen token; the MTP draft uses it as its confidence. Q4E_ARGMAX_CHECK=1 (GPU vs CPU argmax every step, 16 layers): no mismatch.
- Draft-confidence gate (env Q4E_PMIN, now default 0.5): a draft below it is not verified; the engine runs one plain decode step instead (the draft's MTP KV cell is already right). Per-run histogram of confidence vs hit rate.
- `hc_gate_mix2.comp`: the hc gate+mix for both verify tokens with one read of the 2.2 MB Wup weights. `gdn_delta2.comp`: the state is loaded once, token A's state is stored in the spare half, token B continues from registers. 16 layers: verify 50.7 -> 48.6 ms.
- Negative: experts routed for both verify tokens are shared a lot (16 layers, per layer 3.6-5.4 of 8 on average, Q4E_OVERLAP=1), but a 2-token expert kernel that reads each expert once (gen_q4k_moe.py `tok2`, item list from `moe_pair.comp`) is not faster: with per-token branches it is ALU/scheduling bound (gate+up 478-555 us vs 2 x 197 us); branch-free it breaks even on gate+up (386 vs 393 us) and loses on down (338 vs 302 us). Kept behind Q4E_PAIR=1, off.
Full 40 layers + MTP block, one process (logs/moe/mtp/q4e-40l-s24.log):
- Verify path (`--kld-v2`, the arithmetic MTP decoding emits tokens with) vs exact, 765 positions: mean KLD 0.007264, same top-1 98.039 %, PPL ratio 1.00920, max KLD 0.1967 = identical to the decode path (step 20/22). Passes both gates.
- 3 prompts x 128 tokens, ids IDENTICAL to plain decode in every run:
| | agent | zh | code | all 3 |
|---|---|---|---|---|
| plain tok/s | 13.40 | 13.54 | 13.80 | 13.58 |
| MTP, no gate | 14.70 | 15.39 | 15.68 | 15.25 (x1.123) |
| MTP, gate 0.3 | 14.85 | 15.80 | 15.85 | 15.49 (x1.141) |
| MTP, gate 0.5 | 15.05 | 15.72 | 15.94 | 15.56 (x1.146) |
Verify 103-105 ms (step 23: 107-108), draft 14 ms, gated plain step 72 ms. Draft confidence predicts acceptance: drafts with confidence >= 0.9 were right 101 of 102 times (no gate, all prompts), < 0.5 right 18 of 36. Lowest MemAvailable 3.41 GiB; GPU-memory leak after the run again: Unevictable 0.58 -> 4.44 GiB.

### MoE step 25: split-K decode attention, runtime context length (--ctx), GPU-leak tests (2026-12-07)
GPU-memory leak tests (each one process, via scripts/gpu-run.sh; logs/moe/mtp/*leaktest.log): no leak with 30 layers (16.8 GiB on the GPU), with 16 layers + a 13 GiB host-RAM balloon (MemAvailable down to 3.6 GiB), or with all 40 layers at `--cap-gb 17` (16.9 GiB, experts streamed). Every full-model run (21.6-22.6 GiB) leaks 4-8 GiB (this step's: 0.60 -> 5.33 GiB). So the trigger is the size of the GPU allocation (threshold between 17 and 21.6 GiB), not RAM pressure and not the 40-layer code path. Not pinned further (each try costs a reboot).
Changes:
- `qsa_attn_part.comp` + `qsa_attn_comb.comp` replace the converted `attention_decode_gqa` (one workgroup per q head, 16 workgroups; beyond 2048 positions a single-thread scalar loop) in all three paths (decode, verify, batched prefill). Part: workgroup = kv head x chunk of positions (multiple of 16, <= 32 chunks per kv head, Q4E_ATT_NCH), tiles of 16 positions with an online softmax, q of the 8 heads in shared memory. Comb: chunk stats one chunk per lane, weights through shared memory. Q4E_OLDATT=1 restores the old kernel; Q4E_ATTCHK=1 compares both every 97th position (<= 2048).
- `--ctx N` (default 2048 as before, up to 32768): KV cache, rope table and token arrays sized at run time; the start check adds the extra KV bytes; prompts that do not fit are refused instead of overrunning the cache.
- Negative, not kept: subgroupShuffle (dynamic index) in the combine kernel was 7x slower than shared memory; a shuffle-free part kernel (shared-memory partial sums) was 30 % slower; `router_topk` as a rank count over shared memory was bit-identical but 38.8 us vs 18 us.
Checks (16 layers): new vs old attention output max relative difference 4.5e-6 (72 checks up to 1455 positions). KLD one chunk: old kernel reproduces PPL 63475.0287; new 63475.0333, mean KLD 10.474384 both, decode and verify paths identical to each other.
16 layers, 1500-token prompt (logs/moe/q4e-16l-ctx1500-prof.log -> -splitk.log): attention 4352 -> 790 ms, prefill 62.6 -> 84.2 tok/s, decode at ~1500 context 20.9 -> 22.5 tok/s (32 tokens, noisy: 22.5-23.8 over runs). 3500-token prompt with --ctx 4096 (logs/moe/q4e-16l-ctx3500-splitk.log): prefill 80.3 tok/s, decode 24.0 tok/s (the old kernel could not run past 2048).
Full 40 layers + MTP block, one process (logs/moe/quality/q4e-vs-exact-s25.log; `--mtp --ctx 4096 --kld kld-exact-512.bin --kld-both --prompts moe/quality/prompts/mtp-prompts-long.ids --gen 128`):
- Decode path vs exact: mean KLD 0.007264, top-1 98.039 %, PPL ratio 1.00920, max 0.1967 - identical to step 22/24 at every printed digit. Passes.
- Batched prefill path vs exact: mean KLD 0.018443 (step 22: 0.017958), top-1 95.686 % (95.294), PPL ratio 1.00849 (1.01224), max KLD 1.545 at pos 401 (1.290). Relative gate passes (<= 0.02025, >= 94.79 %); the ABSOLUTE gate (<= 0.0183) is MISSED by 0.00014. The int8 activation rounding turns the 1e-6 attention differences into larger ones (the decode path, fp32, did not move); top-1 and PPL got better, the mean got worse through a few positions (quarter 2: 0.034). Reported to the user; not decided.
| prompt | prefill tok/s | plain tok/s | MTP tok/s (gate 0.5) | speed-up | ids |
|---|---|---|---|---|---|
| agent (60 tokens) | 42.7 | 13.72 | 15.80 | 1.152 | identical |
| zh (37) | 36.2 | 13.46 | 15.59 | 1.158 | identical |
| code (51) | 39.0 | 13.80 | 16.58 | 1.201 | identical |
| 3000 tokens (corpus text twice) | 39.8 | 13.03 | 14.40 | 1.105 | identical |
| all 4 | | 13.50 | 15.55 | 1.152 | |
At 3000 tokens of context plain decode keeps 95 % of its short-prompt speed; MTP catch-up over the long prompt takes 7.4 s (per-token MTP steps). Lowest MemAvailable 3.21 GiB.

### MoE step 26: faster batched prefill - 512-token passes, per-token kernels batched, GEMM token groups in one dispatch; bit-identical (2026-12-07)
Ideas checked against strata (github.com/Niko1221/Strata docs): its MoE prompt kernels read each expert once per chunk and use chunks up to 4096 tokens; ours used 64. Its CPU/GPU expert split, PCIe streaming, route-tail skip (KLD 0.0071 -> 0.0133 in its own docs) and q4 KV cache do not apply or fail the gate.
Changes (moe/engine/q4e.c and kernels), all with the same per-token arithmetic as before:
- P1: prefill pass size BMAX 64 -> 512 (env Q4E_BMAX 16..1024; batch buffers about 0.4 MB per token, the start check adds them). Experts are read once per pass (about 16 tokens per expert instead of 2).
- P2: hc_norm, hc_combine, router_topk, moe_act, moe_combine, gdn_post take the token from workgroup y and per-buffer token strides in unused push constants; the batched path launches each once per layer instead of once per token (decode launches y = 1, unchanged). Q4E_PERTOK=1 restores the per-token launches. 16 layers / 1500 tokens: 239k -> 41k launches.
- P3: q8_0p_gemm_i8 (gen_q8_0d.py) runs all 16-token groups of a batch in one dispatch, token groups on grid x and row blocks on grid y (p9 = 1), so neighbouring workgroups share weight rows; the 260-row HC down-inject GEMM had only 17 workgroups per launch (1282 -> 383 ms). Q4E_GEMM_SWAP=0 puts token groups on y (slower for the large matrices: qkvz 1430 -> 1748 ms).
- Tile sweep of q8_0p_gemm_i8 (R NT TH, 16 layers, prefill tok/s): 4 16 64 (kept) 131.7, 8 8 64 133.4, 4 32 64 125.3, 2 32 64 115.8, 4 16 128 131.3 (needs block size 128 from the host, env Q4E_GTH; with 64 it gave wrong ids), 8 16 64 device lost (rc -4, no memory leak). Kept 4 16 64.
Checks (16 layers): batched-prefill KLD over all 3 chunks identical at every printed digit for BMAX 64, 256 and after P2 (mean KLD 9.788499, PPL 35932.3081); decode and verify paths (one chunk) 10.474384 / 63475.0333 as in step 25; 32 generated ids after the 1500-token prompt identical for BMAX 64 / 256 / 512 and after P2/P3. (The ids in logs/moe/q4e-16l-ctx1500-splitk.log differ from gen 9 on; that binary is gone and a BMAX 64 run of this one reproduces the new ids, so they are not a regression of this step.)
16 layers, 1500-token prompt, no profiler (logs/moe/q4e-16l-ctx1500-b256.log, -p123.log): prefill BMAX 64 98.8 tok/s -> 256 109.8 -> 512 114.9 -> + P2 124.6 -> + P3 131.8 tok/s (x1.33); decode 27.8-28.3 tok/s unchanged. Profile after (logs/moe/q4e-16l-ctx1500-p123-prof.log): dense int8 GEMMs 4.50 s and expert GEMMs 3.68 s of 11.96 s kernel time, gdn_delta_b 0.57 s, the per-token PLE GEMVs 0.63 s.
Full 40 layers + MTP block (logs/moe/quality/q4e-vs-exact-s26.log, same command as step 25):
| path vs exact F16 | mean KLD | top-1 | PPL ratio | max KLD |
|---|---|---|---|---|
| decode | 0.007264 | 98.039 % | 1.00920 | 0.1967 |
| batched prefill | 0.018443 | 95.686 % | 1.00849 | 1.5450 |
Both identical to step 25 at every printed digit (the prefill-path absolute-gate question from step 25 is unchanged, not made worse).
| prompt | prefill tok/s (step 25) | plain tok/s | MTP tok/s | ids |
|---|---|---|---|---|
| agent (60 tokens) | 45.7 (42.7) | 13.57 | 15.62 | identical |
| zh (37) | 39.1 (36.2) | 13.61 | 15.27 | identical |
| code (51) | 42.8 (39.0) | 13.94 | 16.53 | identical |
| 3000 tokens | 52.8 (39.8) | 13.04 | 14.56 | identical |
| all 4 | | 13.53 | 15.46 (x1.143) | |
Decode unchanged within run-to-run noise (step 25: 13.50 / 15.55). Short prompts gain only from P2 (they fit in one pass anyway). The MTP block still catches up over the prompt one token at a time: 7.4 s for 3000 tokens (13 % on top of the 56.8 s prefill) - next target, with the dense int8 GEMM kernel itself (about 10 % of the int8-dot peak). Lowest MemAvailable 3.25 GiB. GPU-memory leak after the full run again: Unevictable 0.76 -> 4.15 GiB (reboot needed).

### MoE step 27: batched MTP catch-up over the prompt (2026-12-07)
After a prefill, the MTP block (blk.40) must fill its KV cells for every prompt position; step 26 did this one token at a time on the decode path (7.4 s for a 3000-token prompt on the full model, 13 % on top of the prefill). New `mtp_catchup_b` (moe/engine/q4e.c): the host builds the block inputs [enorm(embed(tok_q)); hnorm(h_{q-1})] for chunks of BMAX/2 = 256 positions exactly as `mtp_step` does, eh_proj runs as one int8 GEMM over all 4 streams, then the block goes through the batched layer path (`run_layer_b`). Its routed experts are Q8_0 (no grouped prefill kernel), so `ffn_block_b` runs them per token with the decode kernel `q8_0p_moe_gemv`; router, top-k, activation, combine and the shared expert are batched. Q4E_MTPCU_OLD=1 (or --nobatch) keeps the per-token catch-up.
This changes only the MTP block's KV cells of the prompt (int8 activations, like the target prefill), so only the drafts can change; every emitted token is still the target's (verify), and the target layers' arithmetic is untouched.
16 layers + MTP block, 4 prompts (logs/moe/mtp/q4e-16l-catchup-new.log vs -old.log): catch-up for 3000 tokens 7.26 -> 3.34 s (3.39 s on a rerun); drafts / verified / accepted counts identical to the per-token catch-up on all 4 prompts; ids identical to plain decode. Profile of the remainder: the per-token Q8_0 expert GEMVs are 1.7 s of it (a grouped Q8_0 kernel would save about 1.2 s, ~2 % of a 3000-token prefill; not done).
Full 40 layers + MTP (logs/moe/quality/q4e-vs-exact-s27.log, same command as step 25/26): KLD vs exact unchanged at every printed digit (decode 0.007264 / 98.039 %, batched prefill 0.018443 / 95.686 %).
| prompt | prefill tok/s | catch-up s (step 26) | plain tok/s | MTP tok/s | accepted / drafts (step 26) | ids |
|---|---|---|---|---|---|---|
| agent (60) | 45.6 | 0.058 (0.141) | 13.68 | 15.51 | 56/72 (56/72) | identical |
| zh (37) | 40.9 | 0.040 (0.082) | 13.67 | 15.65 | 55/74 (55/74) | identical |
| code (51) | 43.0 | 0.050 (0.108) | 13.90 | 16.46 | 60/69 (61/68) | identical |
| 3000 tokens | 53.2 | 3.42 (7.40) | 12.87 | 14.53 | 55/74 (55/74) | identical |
| all 4 | | | 13.52 | 15.51 (x1.147) | 78.2 % (78.8 %) | |
Time to first generated token with MTP for the 3000-token prompt: 56.4 s prefill + 3.4 s catch-up (step 26: 56.8 + 7.4 s). Acceptance moved by one draft on one prompt (code); decode rates are within run-to-run noise of step 26. Lowest MemAvailable 3.50 GiB. GPU-memory leak after the full run: Unevictable 0.60 -> 4.37 GiB (reboot needed).

### MoE step 28: MTP draft head over a token subset (2026-12-07)
The draft's lm_head (248320 x 2048 Q8_0, 9.2 ms of the 13-14 ms draft) now covers only a fixed subset of 86240 tokens (34.7 %): `q4e --draft-vocab moe/engine/draft-vocab.bin` loads a copy of their lm_head rows (179 MiB device memory) and takes the argmax over them; the draft confidence is the softmax over the subset. The target's lm_head is untouched, so every emitted token is still the target's; only drafts of tokens outside the subset are lost.
Subset (moe/tools/draft_vocab.py, local files only, log logs/moe/mtp/draft-vocab-gen.log): the 16384 most frequent tokens of a local corpus (Chinese UI strings from the zh_CN/zh_TW .mo files, llama.cpp Markdown/C++/JS/shell/JSON, Python stdlib; tokenized with llama-tokenize, vocab only) + pure-ASCII tokens with id < 50000 + ASCII/CJK tokens with id < 131072 + other Latin/symbol tokens with id < 20000 + all special tokens, padded to a multiple of 32. Coverage of earlier model output: 98.96 % (full-model generations of step 24), 99.41 % (16-layer), prompts 97.78 / 98.65 %. Frequency-only subsets of the small corpus were worse (32768 tokens: 92.7 %), so were id-prefix subsets (32768: 80-85 %, the Chinese words sit at ids 96k-131k).
16 layers + MTP (logs/moe/mtp/q4e-16l-dv.log vs q4e-16l-catchup-new.log): draft 12.3-13.3 -> 6.3-7.3 ms; 4-prompt MTP total 25.95 -> 29.65 tok/s; ids identical.
Full 40 layers + MTP (logs/moe/quality/q4e-vs-exact-s28.log, same command as step 27 + `--draft-vocab`, gate sweep Q4E_PMIN_LIST=0.5,0.6,0.7): KLD vs exact unchanged at every printed digit (decode 0.007264 / 98.039 %, batched prefill 0.018443 / 95.686 %).
| prompt | plain tok/s | MTP tok/s (step 27) | accepted / drafts (step 27) | draft ms (step 27) | ids |
|---|---|---|---|---|---|
| agent (60) | 13.76 | 16.75 (15.51) | 56/72 (56/72) | 7.5 (13-14) | identical |
| zh (37) | 13.69 | 16.77 (15.65) | 55/73 (55/74) | 7.5 | identical |
| code (51) | 13.50 | 17.84 (16.46) | 61/67 (60/69) | 7.8 | identical |
| 3000 tokens | 13.03 | 15.41 (14.53) | 55/74 (55/74) | 8.0 | identical |
| all 4 | 13.49 | 16.65 (15.51), x1.234 (x1.147) | 79.4 % (78.2 %) | | |
Gate: pmin 0.5 16.65, 0.6 16.61, 0.7 16.40 tok/s, so the default stays 0.5 (ids identical at all three). No draft was lost to the subset on these prompts (accepted counts equal or higher). Lowest MemAvailable 3.24 GiB (step 27: 3.50; the subset head adds 0.18 GiB). This full run did not leak GPU memory (Unevictable 0.60 -> 0.16 GiB), unlike most earlier full runs.

### MoE step 29: faster int8 GEMMs in the prefill (2026-12-07)
Only the dense int8 GEMM kernels changed; both give bit-identical output to the step-28 kernel (all 7 GEMM shapes of the model, 512 tokens: 0 floats differ; port/test/q8g_bench.c).
* `q8_0p_gemm_i8` (gen_q8_0d.py, new INC=2 option, config "8 8 64 2": 8 rows x 8 tokens per thread, 32 rows per workgroup): incremental indices, branch-free full token groups, named accumulators instead of an array. 12352 x 2048 x 512: 45.6 -> 34.3 ms. The old kernel is Q8DCFG="4 16 64" with Q4E_GNT=16 Q4E_GRPW=16.
* new `q8_0p_gemm_k1` (gen_q8_0k1.py "2 2 16 4") for K = 256 (HC up-projection 8192 x 256): each thread computes whole outputs instead of reducing 16 lanes with shuffles, same summation tree (`precise`): 12.1 ms (old) / 10.5 ms (8x8) -> 4.0 ms. Q4E_NOK1=1 turns it off.
16 layers, 1500-token prompt: prefill 131.8 -> 152.3 tok/s (x1.16), 32 ids identical, batched-prefill KLD 9.788499 / PPL 35932.3081 as before (logs/moe/q4e-16l-ctx1500-s29.log, q4e-16l-kld-s29.log). Profile with the 8x8 kernel only (before k1): dense GEMMs 4.50 -> 3.51 s, all kernels 11.96 -> 10.93 s (q4e-16l-ctx1500-s29-prof.log).
Full 40 layers + MTP (logs/moe/quality/q4e-vs-exact-s29.log, same command as step 28): KLD vs exact unchanged at every printed digit (decode 0.007264 / 98.039 %, batched prefill 0.018443 / 95.686 %).
| prompt | prefill tok/s (step 28) | plain tok/s | MTP tok/s | ids |
|---|---|---|---|---|
| agent (60) | 47.5 (45.4) | 13.49 | 16.47 | identical |
| zh (37) | 41.7 (37.8) | 13.47 | 16.85 | identical |
| code (51) | 46.0 (39.6) | 13.52 | 17.39 | identical |
| 3000 tokens | 58.9 (53.2) | 12.96 | 15.24 | identical |
| all 4 | | 13.36 (13.49) | 16.45 (16.65) | |
Decode does not use these kernels; its rates are within run-to-run noise of step 28 and draft/verified/accepted counts are identical. MTP catch-up (3000 tokens) 3.44 -> 3.30 s. Lowest MemAvailable 3.19 GiB; Unevictable 0.23 -> 1.47 GiB.
Negative results: the shared-memory tiled kernel (gen_q8_0g.py, not in the image) at best equalled the old one (register spills); the same incremental-index change on the expert kernels (gen_moe_i8.py) changed their sum by < 1 % and larger tiles were 2-4x slower, so it was not kept.

### MoE step 30: tokenizer, chat server, larger GPU heap for MTP at 16k context (2026-12-08)
New `moe/server/`: `tokenizer.py` (stdlib BPE, the GGUF's qwen4 pre-tokenizer; 160 cases / 53,110 tokens, 0 differences vs `llama-tokenize --no-escape`), `chat.py` (the GGUF chat template in Python, control tokens only from the template, streaming reply parser for reasoning / content / tool calls), `q4server.py` (OpenAI-compatible `/v1/chat/completions`, streaming, tools, reasoning effort, prompt reuse via GDN state snapshots, exact replay of earlier replies, stop on client disconnect) and `index.html`; engine side `moe/engine/serve.h` (`q4e --serve`, stdin/stdout protocol) plus top-k / top-p sampling in q4e.c.

GPU heap: Turnip (Mesa 26.2.7) offers one heap of 3/4 of RAM = 23.02 GiB and refuses allocations beyond it. Full model + MTP head + draft vocabulary needs 22.96 GiB at --ctx 4096; each 1000 tokens of context adds ~0.045 GiB (11 KV caches x 4352 B per position), so MTP stopped at ~4.5k tokens. `port/heapshim.c` (LD_PRELOAD, engine process only) answers `sysconf(_SC_PHYS_PAGES)` so that the heap is `Q4E_GPU_HEAP_GB` (capped at RAM - 5 GiB = 25.69 GiB); the server uses 24 GiB by default.

Full model, server, --ctx 16384, MTP + draft vocabulary, 24 GiB heap (one run, fresh boot):

| request | prompt | prefill | decode | drafts accepted |
|---|---|---|---|---|
| English, 2 sentences, greedy | 36 | 1.37 s | 15.01 tok/s (96 tokens) | 38 / 59 |
| Python code, greedy | 50 (13 cached) | 1.02 s | 16.85 tok/s (600) | 294 / 306 |
| Chinese, thinking, temp 1.0 | 28 | 0.95 s | 14.70 tok/s (500) | 198 / 301 |
| 10,057-token document + question | 10,057 | 234 s = 43.0 tok/s | 13.6 tok/s (113) | 53 / 60 |
| follow-up question | 10,194 (10,170 cached) | 1.0 s | 13.2 tok/s (133) | 59 / 74 |

Same server without MTP (previous boot): 13.0 tok/s on the first request, and the greedy answer is word for word the same with MTP. Answers about the 10k-token document were correct and grounded (it said MTP is not mentioned: the MTP results lie beyond the first 10k tokens). Lowest MemAvailable during the run 2.58 GiB (memguard floor 2.0). 16-layer serve tests: prompt reuse, replay, streaming, tools, disconnect stop; greedy output identical with and without MTP.
GPU leak: the no-MTP full server run (22.42 GiB) leaked 4.6 GiB after Ctrl-C, so the one-full-run-per-boot rule holds for the server: start it once per boot and keep it running. Start it in a terminal (Claude Code's `!` prefix kills it after ~2 minutes).

### MoE step 31-32: tiled attention for prefill and decode, f16 KV cache (2026-12-08)
Clocks were NOT pinned in this session (GPU governor simple_ondemand, 270-690 MHz), so single-run rates carry a few % of noise (16-layer repeats differed by up to 8 % in prefill).

**Prefill attention (step 31).** Until now the batched prefill ran the QSA attention one token at a time with the decode kernels (qsa_prep, qsa_attn_part, qsa_attn_comb, qsa_gate: 4 launches per token and layer). New `port/native/qsa_attn_pf.comp`: one workgroup per (kv head, 2 tokens, key chunk), causal mask, online softmax over tiles of 4 keys staged in shared memory; each thread owns 2 query heads and 16 dims of each (16 lanes per query, 4 xor-shuffles per score). qsa_prep, qsa_gate and qsa_attn_comb got a batched form (workgroup y = token; the decode calls pass zero strides, so they are unchanged). Key chunks (merged by qsa_attn_comb) are used only when a batch gives fewer than 256 workgroups (short follow-ups at long context). `Q4E_PFA_OLD=1` keeps the per-token path, `Q4E_PFACHK=1` compares every batch with it.
Shape search (4 layers = 1 QSA layer, 7999-token prompt, profiler; logs/moe/attn/prof4l-L-*.log): per-token decode kernels 4.02 s of attention; new kernel 8 lanes x 2 tokens x 4-key tiles 2.24 s, + 2 heads per thread with 16 lanes 1.82 s (x2.2). Token reuse alone barely helps (the kernel is ALU/latency bound, ~250 GFLOP/s); every shape that spilled registers (ir3 limits a workgroup of 128+ threads to 32 vec4 registers, 64 threads to 48) was 3-10x slower. The first versions ran so long that the msm hangcheck reset the GPU (journal: "hangcheck detected gpu lockup", no memory leaked); dispatches are now capped at 1.5e9 token x key pairs (about 50 ms) by splitting the batch.
A full-model 512-token batch then became one ~9 s GPU submission (the per-token launches used to force a flush every 4096 launches) and hangcheck reset the GPU in the first full-model run; step_batch now synchronizes every 4 layers (`Q4E_SYNC_LAYERS`).
Check (Q4E_PFACHK, 4 layers, 4569-token prompt, every batch): max |d| / max |ref| <= 8.6e-6 against the per-token kernels; with chunking and sub-batches forced (Q4E_PFA_WG=100000 Q4E_PFA_TKMAX=2e5) <= 1.2e-6 (logs/moe/attn/pfachk-*.log).
16 layers, 8000-token prompt, --ctx 8192, no profiler: prefill 124.37 -> 143.89 tok/s (x1.157; logs/moe/attn/e2e-16l-8k-old.log, -final.log). The 16-layer model's greedy ids (digit noise with near-tied logits) diverge from gen 2 on; this change is not bit-identical (summation order), so the full-model KLD below is the quality check.

**Decode attention and f16 KV cache (step 32).** The K/V cache is stored as f16 (`packHalf2x16` in qsa_prep; the attention kernels unpack to f32 and compute in f32): 4352 -> 2304 B per position and QSA layer (12 caches: 0.37 GiB less at 16k context). Measured on 16 layers at 8k, the f16 cache alone did not speed up decode: the split-K decode kernel qsa_attn_part takes ~0.94-0.98 ms per QSA layer either way (it is not bandwidth bound; 64 chunks instead of 32 did not help either; logs/moe/attn/kv-*.log). Decode and MTP verify now use `qsa_attn_pf1` (the prefill kernel with 1 token per workgroup, 64 key chunks): 0.98 -> 0.58 ms per QSA layer at 8k, 16-layer decode at 8k 22.3 -> 23.4 tok/s (logs/moe/attn/decpf-*.log). `Q4E_DECATT_OLD=1` keeps qsa_attn_part. 4 layers: 64 decode ids identical to qsa_attn_part (logs/moe/attn/dec-4l-*.log); 16 layers + MTP: ids identical with and without MTP on all 4 prompts (logs/moe/attn/mtp-16l-s32*.log).
Full 40 layers + MTP block + draft vocabulary, one process, 24 GiB GPU heap (heapshim), --ctx 12288, `--kld kld-exact-512.bin --kld-both --prompts logs/moe/attn/prompts-s32.ids --gen 128` (the step-29 prompt set + a 10,000-token prompt cut from RESULTS.md; logs/moe/quality/q4e-vs-exact-s32.log):
| path vs exact F16 | mean KLD (step 29) | same top-1 (step 29) | PPL ratio (step 29) | max KLD |
|---|---|---|---|---|
| decode | 0.007903 (0.007264) | 97.778 % (98.039 %) | 1.00706 (1.00920) | 0.4297 |
| batched prefill | 0.017360 (0.018443) | 95.163 % (95.686 %) | 1.00519 (1.00849) | 1.0706 |
| batched prefill, f32 KV cache (attribution run, same code otherwise) | 0.019410 | 95.163 % | 1.01036 | 1.4109 |
Gates (PROTOCOL.md): decode passes the absolute and the relative gate (limits 0.00849 / 97.54 %). Batched prefill passes the absolute gate (0.0183 / 95.16 %; it missed it by 0.00014 since step 25) and the relative KLD limit (0.0208), but misses the relative top-1 limit (95.186 %): 728 of 765 positions agree vs 732 before, one position short of the limit. The f32-KV run has the same 95.163 %, so the 4 positions come from the new attention's summation order (outputs agree with the old kernels to ~1e-6 relative), not from the f16 cache; the f16 cache lowered KLD 0.0194 -> 0.0174. Committed with the user's approval (2026-12-08).
| prompt | prefill tok/s (step 29) | plain tok/s (step 29) | MTP tok/s (step 29) | accepted / drafts | ids |
|---|---|---|---|---|---|
| agent (60) | 52.65 (47.5) | 13.36 (13.49) | 16.27 (16.47) | 53/75 | identical |
| zh (37) | 45.48 (41.7) | 13.27 (13.47) | 16.40 (16.85) | 56/73 | identical |
| code (51) | 50.46 (46.0) | 13.57 (13.52) | 16.82 (17.39) | 59/69 | identical |
| 3000 tokens | 66.10 (58.9) | 12.76 (12.96) | 15.58 (15.24) | 52/76 | identical |
| 10,000 tokens | 54.16 (step 30 server, another 10,057-token text: 43.0) | 12.42 | 14.31 | 51/77 | identical |
| all 5 | | 13.06 | 15.82 (x1.211), 73.2 % accepted | | |
Prefill: 3000 tokens x1.12, 10k tokens about x1.26; short prompts +9-10 % (fewer launches). Short-context decode is unchanged within the noise of unpinned clocks (attention is a small part there); the decode-attention gain shows at long context (16 layers at 8k: +5 %), but no same-text full-model baseline at 10k was run. MTP catch-up: 3000 tokens 2.90 s (step 29: 3.30), 10k tokens 11.5 s. Time to first token for 10k tokens: 184.6 s prefill + 11.5 s catch-up (step 30 server: 234 s prefill). Lowest MemAvailable 2.63 GiB at --ctx 12288. GPU memory: the main run leaked nothing (Unevictable 0.49 -> 0.29 GiB); the f32-KV attribution run afterwards leaked 3.0 GiB (0.29 -> 3.30), so a reboot is needed.

### MoE step 33: dense attention beyond 2048 tokens is not the model (2026-12-08)
qwen4exp's QSA layers attend to the 512 best-scored blocks of 4 positions plus the token's own incomplete block (llama.cpp build_qsa_sel); below 2052 positions that is every key.
The engine attended to every key at any length. Size of the error, measured inside llama.cpp CPU on the same Q4 weights (scripts/kld-long-ref.sh: 4096-token chunks of llama.cpp's
docs/build.md, 2 chunks, scored positions 2048..4094; the dense run overrides indexer.top_k so every block is kept):
| llama.cpp dense vs llama.cpp as the model is | mean KLD | same top-1 | max KLD | PPL ratio |
|---|---|---|---|---|
| 4096-token context | 0.0550 +/- 0.0033 | 93.99 % | 6.96 | 1.0017 |
For comparison the whole engine's quality limit at 512 tokens is 0.0183 / 95.16 %. (Logs logs/moe/quality/long/.)

### MoE step 34: PLE layer on the GPU (2026-12-08) - full-model run below
The per-layer embedding ran on the host in the middle of every step (GPU sync, read-back, double-precision loops, upload) after two GPU GEMVs. Now: n-gram rows gathered and the
GEMVs launched before layer 0, `ple_gate.comp` + `ple_conv.comp` at layer 1, history ring in device memory, no sync inside the step; prefill runs it batched (two tokens read the
PLE weights once). The table rows of a batch are also requested together (MADV_WILLNEED) so page faults read the SSD in parallel. Q4E_PLE_HOST=1: old path; Q4E_PLECHK=1: compare.
Checked: GPU vs host values <= 2.3e-7 relative (4 and 8 layers, batches of 512 and single tokens); host path of the new binary gives the same ids as the step-32 binary (8 layers,
48 tokens); the GPU path's ids differ from the 4th token (8-layer model, near-tied logits); MTP ids identical to plain decode (16 layers, 3 prompts); serve-mode snapshot restore
gives the same ids as a fresh process (16 layers). Not measured: speed on an idle board, full-model KLD.

### MoE step 35: QSA sparse selection (2026-12-08) - full-model run below
Per QSA layer (and the MTP block): `qsa_idx_gemm` (BF16 indexer projections, fp32 sums), `qsa_idx_prep` (raw key to an f16 cache; query RMS norm + rope), `qsa_idx_pool`
(pooled key per completed block of 4), and beyond 2051 positions `qsa_idx_score` + `qsa_idx_select` (exact top 512 by bisection on the score bits, ties by lowest block) -> a bit mask
per token that `qsa_attn_pf` / `qsa_attn_pf1` apply; key tiles nobody in the workgroup selected are not loaded. Q4E_QSA_DENSE=1: old behaviour.
Checked (4 layers, 3000 tokens): CPU recomputation of the selection (Q4E_QSACHK=1): 152 of 488k selected blocks' mask bits differ over 952 tokens, all within 7.8e-4 relative of the
512th score (near-ties); with every block kept (Q4E_QSA_TOP=8192) the ids equal the dense path (64 tokens). Not checked: MTP, serve and speed beyond 2051 positions, full-model KLD
against the llama.cpp reference. Full test: `bash scripts/test-full-s35.sh` (about 30 min, one run per boot), waits for the user's permission.

### MoE steps 34-35: full-model run (2026-12-08)
`bash scripts/test-full-s35.sh`: 40 layers + MTP + draft vocabulary, one process, 24 GiB heap, --ctx 12288 (logs/moe/quality/q4e-vs-exact-s35.log).
| KLD | mean KLD (step 32) | same top-1 (step 32) | PPL ratio | max KLD |
|---|---|---|---|---|
| 512 tokens vs exact F16, batched prefill | 0.016750 (0.017360) | 95.817 % (95.163 %) | 1.01179 | 1.1787 |
| 512 tokens vs exact F16, decode | 0.007999 (0.007903) | 97.778 % (97.778 %) | 1.00760 | 0.4295 |
| 4096 tokens vs llama.cpp Q4 (positions 2048..4094), batched prefill | 0.055115 | 93.845 % | 0.99820 | 6.04 |
| 4096 tokens vs llama.cpp Q4, decode | 0.052870 | 93.649 % | 1.00694 | 3.17 |
Gates (PROTOCOL.md, 512 tokens): both paths pass the absolute and the relative gates; the prefill top-1 is back above the relative limit that step 32 missed by one position.
4k: the engine is as far from llama.cpp's real model as llama.cpp's own dense attention is (0.0550 / 93.99 %, step 33), on both paths. So either the engine's selection does not match llama.cpp's,
or the distance at 4k has another cause and the selection changes little. Not decided by this run: the next full run repeats the 4k KLD with dense attention in the same process (`Q4E_KLD_DENSE=1`).
| prompt | prefill tok/s (step 32) | plain decode tok/s (step 32) | MTP tok/s (step 32) | accepted / drafts | ids |
|---|---|---|---|---|---|
| agent (60) | 55.51 (52.65) | 12.81 (13.36) | 15.41 (16.27) | 56/72 | identical |
| zh (37) | 47.71 (45.48) | 12.77 (13.27) | 14.84 (16.40) | 50/78 | identical |
| code (51) | 52.65 (50.46) | 12.84 (13.57) | 15.76 (16.82) | 59/69 | identical |
| 3000 tokens | 67.01 (66.10) | 11.77 (12.76) | 13.52 (15.58) | 54/74 | identical |
| 10,000 tokens | 62.37 (54.16) | 11.29 (12.42) | 12.26 (14.31) | 47/82 | identical |
| all 5 | | 12.26 (13.06) | 14.23 (15.82), 70.9 % accepted | | |
Prefill: short prompts +4-6 %, 10k tokens +15 % (attention over at most 2048 keys). Decode REGRESSED: -4 to -5 % on short prompts (no selection runs there), -8 to -9 % at 3k-10k,
MTP -6 to -14 %. Not yet attributed (PLE on the GPU, the per-token indexer launches, or the selection beyond 2051 positions); next: 16-layer profile with Q4E_QSA_DENSE / Q4E_PLE_HOST toggles.
Lowest MemAvailable 3.45 GiB. GPU memory leaked 5.1 GiB (Unevictable 0.49 -> 5.60 GiB): reboot before the next full run.

### NPU feasibility test: Hexagon V68 matmuls on our shapes (2026-12-08, no engine change)
Setup: strongtz/llama.cpp branch sc8280xp-v68 (d57f190, MIT; Hexagon V68 port of ggml-hexagon) in src/llama.cpp-npu, Hexagon SDK 6.7.0.0 (x86-64 Linux build from github.com/snapdragon-toolchain/hexagon-sdk) in src/hexagon-sdk. The SDK has no ARM64 Linux host build: hexagon-clang and qaic run under qemu-user (binfmt) with a private x86-64 sysroot (src/x86-sysroot: libc6, libgcc-s1, zlib1g, libgmp10, libatomic1 from the Ubuntu 26.04 amd64 archive; QEMU_LD_PREFIX). Host side built natively with gcc; only the v68 skel. Local patch (logs/npu/llama.cpp-npu-q8b.patch): Q8B_SHAPES=1 makes `test-backend-ops perf` run the model's prefill matmul shapes; v68 skel only.
The DSP library loads in the CDSP's unsigned PD (no signing), HMX works. Correctness vs CPU (test mode, NMSE < 5e-4): 541 cases of MUL_MAT / MUL_MAT_ID with q4_K, q5_K, q6_K, q8_0 OK, 0 FAIL.

| matmul, 512-token pass (one layer) | GPU now (step 29 kernels) | NPU (fp16 HMX) |
|---|---|---|
| GDN qkvz 12352 x 2048, Q8_0 | 34.3 ms | 4.95 ms (5.24 TFLOPS) |
| out-projection 2048 x 4096, Q8_0 | | 1.83 ms |
| routed experts gate+up Q4_K + down Q5_K (256 experts, top 8) | ~76 ms | 29.2 + 15.5 = 44.7 ms (0.55-0.61 TFLOPS) |

The expert time is nearly flat in the pass size (K-quant dequantization dominates: each expert sees ~16 tokens of a 512-token pass): q4_K gate 14.6 ms at 512 tokens, 15.5 at 1024, 17.6 at 2048 (1.95 TFLOPS). Dense matmuls stay at ~5.2 TFLOPS at any size (logs/npu/perf-512.txt, perf-1024-2048.txt).
Per token per layer: dense 146 us (GPU) -> ~18 us (NPU); experts 153 us (GPU) -> 87 us (NPU, 512-token pass) / 26.5 us (2048-token pass).
Blocker found: the NPU kernels only read their own 32x32-tile weight layout (GGML_HEXAGON_RT_REPACK=0: every shape "not supported"), and RAM has no room for a second copy of the 21 GB of weights. One shared copy needs either new DSP dequantization from the GPU layouts (q8_0p, K-quant repacks) or GPU kernels for the tile layout.
Estimate (not measured end to end), prefill at 3k tokens (now 66.1 tok/s = 15.1 ms/token: matmuls ~12.0, rest ~3.1) / 10k (54.2 tok/s):
dense only on the NPU ~99 / ~75 tok/s; dense + experts with 2048-token passes ~195 / ~118 tok/s; with GPU/NPU overlap ~250-300 / ~140-150 tok/s. Decode unchanged.

### NPU steps N1 + N1q: GPU memory mapped into the DSP, dense matmul straight from the GPU's q8_0p weights (2026-12-09, no engine change)
Code: moe/npu/ (own DSP library q8bnpu: IDL, DSP side dsp/q8bnpu.c + dsp/q8bnpu_mm.c, host npu.c, probe npu_probe.c), scripts/build-npu.sh (hexagon-clang under qemu-user as in the
feasibility test; HVX/HMX helpers and the HMX dot-product kernel from the fork, MIT). port/backend_vk.c: Q4E_DMABUF=1 makes every allocation exportable as a dma-buf
(VK_KHR_external_memory_fd + VK_EXT_external_memory_dma_buf) and adds q8b_vk_export(); without the variable nothing changes (same extensions, no pNext chains).

N1, plumbing (logs/npu/n1-probe.log, n1-maptotal.log): Vulkan memory -> dma-buf fd -> fastrpc_mmap -> HAP_mmap works, no copy.
| item | measured |
|---|---|
| npu_open (unsigned PD, power vote) | 27-37 ms |
| map 16 / 128 / 256 / 384 / 448 MiB | 1.43 / 2.28 / 2.00 / 2.59 / 2.43 ms (host fastrpc_mmap is nearly all of it); unmap 0.4-2.1 ms |
| largest single map | 448 MiB works, 512 MiB fails in fastrpc_mmap (0x1) |
| mapped at once | 13 x 256 MiB = 3.25 GiB (DSP addresses 0x20000000-0xEFFFFFFF); the 14th fails in HAP_mmap (0x80000600) |
| HVX read of GPU memory, 1 / 2 / 4 threads | 5.2 / 10.8-12.5 / 21.7-24.8 GB/s, checksums ok |
| HVX write (fill), 4 threads | 37-41 GB/s; the host reads the DSP's data correctly (after a DSP cache flush) |
| coherency GPU/CPU -> DSP | a host rewrite was read correctly even without a DSP cache invalidate |
| DSP cache invalidate / flush | 48 ms per GiB (both) |
D1 passes: the weights (~20 GB) cannot all be mapped at once, but mapping costs ~5-8 ms per GiB, so remapping every layer once per prefill pass costs ~0.1-0.16 s per pass (2-3 % of a
512-token pass, < 1 % of a 2048-token pass). The NPU maps layer windows of <= 3 GiB in pieces of <= 448 MiB.

N1q, dense matmul from q8_0p (logs/npu/n1q-mm-512.log, n1q-mm-2048.log, n1q-mm-512-3thr.log): blk.0.attn_qkv_gate (12288 x 2048, real Q8_0 weights repacked to q8_0p as on the
GPU), activations N(0,1) with 1 % outlier channels x10 (as after an RMS norm), fp32 in, fp32 out, every 8th output column checked against fp64 with the exact weights.
| version | M = 512: DSP time | notes |
|---|---|---|
| 1, phases in sequence | 39.6 ms (dequant 31.4) | first working run; the DSP read W without prefetch |
| 1 + L2 prefetch per 32-row tile | 14.4 ms (dequant 2.6 + scatter 3.8, HMX 4.6) | |
| 2, pipelined (below) | 9.0-9.3 ms with cache maintenance, 7.8 ms without | M = 2048: 36.3-36.9 / 31.2 ms; 3 HVX threads as fast as 4 (8.8 ms) |
| GPU now (step 29 kernels), same shape | 34.3 ms | x3.8 (x4.4 without cache maintenance) |
| fork, its own tile layout | 4.95 ms | the gap is our dequantization: HVX busy 6.7 ms vs HMX 4.5 ms |
Version 2: an HMX thread of its own multiplies group g-1 while 4 HVX threads dequantize group g (whole 32-row tiles, next tile L2-prefetched) and widen the outputs of group
g-2; each 32 x 64 block is transposed in registers (5 vshuff stages, two passes so nothing spills) straight into the HMX weight layout instead of the fork's vscatter;
weight tiles sit in the second VTCM page (HMX reads them there correctly), 12 column tiles per group, double-buffered.
| error vs fp64 (786,432 outputs, rms 1.653) | NMSE | max error / rms |
|---|---|---|
| NPU, fp16 activations and weights on HMX | 1.29e-7 | 6.9e-3 |
| GPU path emulated (int8 activations per 32, q8_quant.comp rounding) | 9.25e-5 | 9.6e-2 |
D2 = yes: with fp16 activations the matmul error is ~720x smaller than the GPU int8 path's, so moving the dense prefill matmuls to the NPU should lower the prefill KLD
(to be measured in the full run of N2); step Q is not needed for these matmuls.
Pitfalls found (for later steps): (1) HAP_compute_res in cache mode only reserves: the VTCM and HMX are granted by HAP_compute_res_acquire_cached(); before that, VTCM stores fail
with AEE_EBADPERMS (0x4e) and hmx_lock returns 1. (2) V68 HMX needs its own power vote (HAP_power_set_HMX). (3) int8 -> fp16 via the 0x6600 magic number is NOT exact through
a qf16 subtraction (qf16 keeps one significant bit less than fp16: NMSE 1.2e-4); exact: (1536 + q)*d - 1536*d in qf32, rounded once. (4) A 32-vector transpose in one pass
spills to the DDR stack (4 KB frame): 3x slower than two passes of <= 8 live vectors.

### MoE step 36 (A1): decode regression of steps 34-35 found and fixed - QSA indexer on one workgroup (2026-12-09, 16 layers)
16-layer runs (logs/moe/a1/), prompts of 60 / 37 / 51 / 3000 tokens from the step-32 set, 128 tokens greedy, plain decode tok/s (16 layers: 4 QSA layers, as in 40 layers 10 of 40):
| build / switch | 60 | 37 | 51 | 3000 | log |
|---|---|---|---|---|---|
| step 35 (HEAD before this step) | 26.98 | 26.66 | 26.63 | 24.86 | l16-head |
| step 35, Q4E_PLE_HOST=1 (PLE back on the CPU) | 26.44 | 25.88 | 25.70 | 23.63 | l16-plehost |
| step 35, Q4E_QSA_DENSE=1 (no indexer, dense attention) | 28.87 | 28.34 | 28.33 | 26.98 | l16-qsadense |
| step 36: indexer projection split over K for <= 4 tokens | 28.54 | 28.45 | 28.29 | 26.77 | l16-idxgv |
| same, Q4E_IDXG_OLD=1 (old kernel) | 27.15 | 26.67 | 26.89 | 24.90 | l16-idxgold |
| step 36 + selection scores cached in shared memory (final) | 28.71 | 28.40 | 28.22 | 26.92 | l16-sel |
| Q4E_QSA_DENSE=1, same build | 28.85 | 28.44 | 28.39 | 27.81 | l16-qsadense2 |
10,000-token prompt (--ctx 12288): final 25.69 tok/s, dense 25.67 (l16-10k-sel, l16-10k-dense).
Cause: qsa_idx_gemm gives one thread 4 rows x the whole K = 2048; a decode token (B = 1) ran its 128 indexer rows (640 beyond 2051 positions) on ONE workgroup (three),
latency-bound, in every QSA layer. PLE on the GPU is not the cause (on the CPU it is slower). Fix: port/native/qsa_idx_gemv.comp (one workgroup = 4 rows, the 64 threads
split K, subgroupAdd) for B <= 4; qsa_idx_select reads the scores once into shared memory (contexts up to 16384) instead of 31 times from global memory.
Decode is back to the dense speed on short prompts (+5-7 % vs step 35) and at 3000 tokens (+8 %, within ~3 % of dense, run-to-run noise at 3k is ~3 %); generated ids
identical to the old kernel's (l16-idxgv vs l16-idxgold, l16-sel vs l16-idxgv). Step-35 backend vs this one (port/backend_vk.c with the opt-in dma-buf export): ids identical.
Found on the way (prefill, step 37): the batched qsa_idx_gemm takes 59.6 ms per 512-token pass beyond 2048 positions (640 x 2048 x 512, ~22 GFLOPS): ~8 s of a ~65 s
10k-token prefill on 16 layers (KUDA_VK_PROF, l16-10k-prof).

### MoE step 37: tiled indexer GEMM for prefill passes (2026-12-09, 16 layers)
port/native/qsa_idx_gemm_t.comp: one workgroup of 128 threads = 64 rows x 64 tokens, K in chunks of 16 through shared memory, 4 rows x 8 tokens per thread (same
BF16 weights, fp32 accumulation); Q4E_IDXG_OLD=1 restores both old indexer kernels. KUDA_VK_PROF (l16-10k-s37-prof vs l16-10k-prof): 640 x 2048 x 512 pass
59.6 ms -> 2.68 ms (x22); indexer GEMM total in a 10k-token prompt 8.2 s -> 0.47 s.
fp64 check of the selection (Q4E_QSACHK=1, 4 layers = one QSA layer, 3000-token prompt, logs/moe/a1/l4-qsachk-*.log): mask bits differing from the fp64 selection
324 (tiled) vs 328 (old) of 1.49 M selected, every differing pool within 1.4e-3 (relative) of the cut: rounding ties, same accuracy.
| 16 layers | prefill 3000 tok | prefill 10,000 tok | decode 60 / 37 / 51 / 3000 / 10,000 |
|---|---|---|---|
| step 36 (l16-sel, l16-10k-sel) | 163.2 tok/s | 148.1 tok/s | 28.71 / 28.40 / 28.22 / 26.92 / 25.69 |
| step 37 (l16-s37, l16-10k-s37) | 167.0 (+2.3 %) | 162.3 (+9.6 %) | 28.42 / 28.19 / 28.16 / 26.44 / 25.53 |
Generated ids identical on the three short prompts; the 3000-token prompt diverges at token 8 (selection ties in the prefill, 16-layer output is degenerate anyway):
checked by the full-model KLD (scripts/test-full-s37.sh, with A2's dense pass).

### MoE steps 36-37: full-model run + A2 (2026-12-09, scripts/test-full-s37.sh, logs/moe/quality/q4e-vs-exact-s37.log)
| check | step 37 | step 35 |
|---|---|---|
| 512 tokens vs exact F16, batched prefill: KLD / top-1 | 0.016750 / 95.817 % | 0.016750 / 95.817 % |
| 512 tokens vs exact F16, decode | 0.007999 / 97.778 % | 0.007999 / 97.778 % |
| 4096 tokens vs llama.cpp Q4, batched prefill (sparse QSA) | 0.052702 / 93.942 % | 0.055115 / 93.845 % |
| 4096 tokens vs llama.cpp Q4, decode (sparse QSA) | 0.052951 / 93.698 % | 0.052870 / 93.649 % |
| 4096 tokens vs llama.cpp Q4, batched prefill, dense QSA (A2, same process) | 0.053507 / 93.576 % | - |
512 tokens: identical to step 35 (below 2048 positions every pool is selected, so the dense pass is identical too); gates pass. MTP ids identical on all 5 prompts.
A2: the engine's dense attention (0.0535) is as far from llama.cpp's sparse model as the engine's sparse attention (0.0527) and as llama.cpp's own dense attention
(0.0550, step 33). The selection changes the 4k result only a little; the ~0.053 at 4k is the distance any change of the attention path produces at that length
(long-context sensitivity), not a wrong selection. A2 closed; no further work unless a task-level quality problem shows up.
| prompt | prefill tok/s (step 35) | plain decode tok/s (step 35) | MTP tok/s |
|---|---|---|---|
| agent (60) | 54.40 (55.51) | 13.52 (12.81) | 16.56 |
| zh (37) | 46.86 (47.71) | 13.38 (12.77) | 15.97 |
| code (51) | 50.57 (52.65) | 13.48 (12.84) | 16.80 |
| 3000 tokens | 68.66 (67.01) | 12.76 (11.77) | 14.53 |
| 10,000 tokens | 66.00 (62.37) | 12.28 (11.29) | 14.11 |
| total, 5 prompts x 128 tokens | | 13.07 (12.26, +6.6 %) | 15.52 (14.23, +9.1 %) |
Decode is back above step 32 (13.36 / 13.27 short); 10k prefill +5.8 %. Lowest MemAvailable 3.30 GiB; Unevictable 0.60 -> 0.05 GiB after the run.

### NPU step N2: dense prefill matmuls on the Hexagon NPU (2026-12-09, 16 layers; logs/moe/n2/)
Engine build NPU=1 scripts/build-q4e.sh -> build-llm-vk/q4e-npu, run with Q4E_NPU=1 (implies Q4E_DMABUF=1) and ADSP_LIBRARY_PATH=build-npu/dsp. Prefill passes of
>= 64 tokens (Q4E_NPU_MINB) send the GDN in-projection (12352 x 2048), the QSA qkv (9216 x 2048), both out-projections (2048 x 4096) and the shared expert gate/up
(1024 x 2048) to the NPU: each weight and batch buffer is mapped into the DSP once (57 dma-buf maps for 16 layers), the call is kuCtxSynchronize + one FastRPC call,
fp32 x read from and fp32 y written to GPU memory, no copy. The shared expert down projection (2048 x 512) stays on the GPU (Q4E_NPU_MINK=1024: 2.6 ms on the NPU).
Fix on the DSP: cache maintenance covered m * stride, past the end of column slices (x = bHH + 8 slots) -> AEE_EBADPERMS 0x4e; now (m-1) * stride + cols.
Q4E_NPU_CHK=1 (l4-chk.log, 228 calls, 4 layers, 3000-token prompt): NMSE NPU vs GPU int8 path <= 7.3e-6 (in-projections), <= 2.3e-4 (K = 4096 out-projections),
i.e. the GPU int8 error (N1q: NPU 1.3e-7 vs fp64, GPU 9.2e-5). NPU time per call (DSP side, 512 tokens): 12352 x 2048 9.6-11.3 ms, 9216 x 2048 8.1-8.8,
2048 x 4096 8.2-9.9 (mb halves to 256 at K = 4096: the weights are dequantized twice), 1024 x 2048 1.4-1.5.
| 16 layers | prefill 3000 tok | prefill 10,000 tok | decode 60 / 37 / 51 / 3000 / 10,000 |
|---|---|---|---|
| step 37, GPU only (l16-s37, l16-10k-s37) | 166.95 tok/s | 162.31 tok/s | 28.42 / 28.19 / 28.16 / 26.44 / 25.53 |
| N2, Q4E_NPU=1 (l16-npu, l16-10k-npu) | 180.17 (+7.9 %) | 174.83 (+7.7 %) | 28.27 / 27.25 / 27.17 / 25.88 / 25.47 |
Short prompts (< 64 tokens) do not use the NPU (decode differences = run-to-run noise of this build; decode never calls the NPU). MTP ids identical to plain on all
prompts. The serial GPU -> NPU -> GPU hand-off costs the rest: 1018 calls per 10k prefill, DSP busy 6.5 s of 57 s. Quality (fp16 activations, expected lower prefill
KLD): scripts/test-full-n2.sh in the next boot (one full run per boot; this boot's run was steps 36-37).

### NPU step N2: full-model run (2026-12-09, fresh boot, scripts/test-full-n2.sh, logs/moe/quality/q4e-vs-exact-n2.log) - speed +13 %, prefill KLD gate FAILS
| check | N2, Q4E_NPU=1 | step 37, GPU only |
|---|---|---|
| 512 tokens vs exact F16, batched prefill: KLD / top-1 | **0.021471** / 95.163 % (gate 0.0183 / 95.16 %: KLD fails) | 0.016750 / 95.817 % |
| 512 tokens vs exact F16, decode (no NPU) | 0.007999 / 97.778 % | 0.007999 / 97.778 % |
| 4096 tokens vs llama.cpp Q4, batched prefill | 0.054418 / 93.258 % | 0.052702 / 93.942 % |
| 4096 tokens vs llama.cpp Q4, decode | 0.052951 / 93.698 % | 0.052951 / 93.698 % |
| prefill 3000 / 10,000 tokens | 77.65 / 74.66 tok/s | 68.66 / 66.00 (+13.1 %) |
| plain decode / MTP, 5 prompts | 13.21 / 15.71 tok/s | 13.07 / 15.52 |
MTP ids identical to plain on all prompts; 8673 NPU matmuls, DSP busy 51 s, 129 maps, no errors; lowest MemAvailable 3.17 GiB. The KLD rise is spread over the
position quarters (0.0157 / 0.0079 / 0.0353 / 0.0271 vs 0.0113 / 0.0089 / 0.0260 / 0.0210), not one outlier.
Diagnosis on 16 layers (logs/moe/n2/), new debug switches in q4e.c: Q4E_NPU_CHK (each NPU call against the GPU path and an fp64 reference on 32 sampled rows, plus
all 64 GDN beta/alpha rows: worst-row error, relative bias, subnormal weights), Q4E_NPU_STALE (GPU re-reads each NPU output, bit-compare with a fresh copy),
Q4E_NPU_MASK (call classes), Q4E_LOFF (engine layer L loads blk.L+k, for checking later layers' weights), Q4E_KLD_SAVE (write our own log-probs as a KLD base file).
- Every call is more accurate on the NPU, all 40 layers (Q4E_LOFF 0/16/24, 511- and 512-token passes): NMSE vs fp64 NPU 5e-8..2e-6, GPU int8 path 4e-6..8e-4; worst
  single row NPU <= 2e-5, GPU <= 4e-3; beta/alpha rows NPU ~1e-7, GPU ~2e-5 (0-3 % of their weights are fp16-subnormal: no effect); relative bias NPU +-1e-5 random
  sign, GPU -1e-5..-7e-5 (the int8 path shrinks outputs slightly).
- No stale data: 612 GPU re-reads of NPU outputs bit-identical; KLD with extra synchronisation after every call identical to the plain NPU run (9.802026, 16 layers).
- 16-layer KLD against the engine's own decode path (fp32 activations; l16-dec.bin via Q4E_KLD_SAVE): GPU prefill 0.004402, NPU prefill 0.004464; per class
  GDN in 0.004706, out-projections 0.004197, QSA qkv 0.004414, shared gate/up 0.004087. Dense-matmul precision does not decide how far prefill is from decode;
  the classes move the metric by +-7 % in both directions, like noise.
Conclusion: the NPU path is correct and numerically better per call, yet the full-model prefill KLD is worse; the prefill-vs-exact gap comes from elsewhere (int8
expert activations / batched kernels) and the 512-token KLD reacts strongly to small changes. Q4E_NPU stays opt-in (off by default). Open: is +0.0047 systematic or
the metric's sensitivity? Next boot: test-full-n2.sh with Q4E_NPU_MASK=18 (classes that moved the 16-layer metric down), or a GPU-only run with an equally small
perturbation to measure the noise floor.

### NPU step N2: full-model run with Q4E_NPU_MASK=18 (2026-12-09 18:02, fresh boot, clocks NOT pinned: speed indicative only; logs/moe/quality/q4e-vs-exact-n2-m18.log)
NPU only for the out-projections (2048 x 4096) and the shared expert gate/up (1024 x 2048); GDN in-projection and QSA qkv on the GPU.
| check | GPU only (step 37) | NPU all (N2) | NPU mask 18 |
|---|---|---|---|
| 512 prefill vs exact: KLD / top-1 / PPL ratio / max KLD | 0.016750 / 95.817 % / 1.01179 / 1.18 | 0.021471 / 95.163 % / 1.01263 / 1.82 | 0.018365 / 94.641 % / 1.00714 / 0.78 |
| 512 decode vs exact (no NPU) | 0.007999 | 0.007999 | 0.007999 |
| 4096 prefill vs llama.cpp Q4: KLD / top-1 | 0.052702 / 93.942 % | 0.054418 / 93.258 % | 0.056147 / 93.234 % |
| prefill 3000 / 10,000 tok/s | 68.66 / 66.00 | 77.65 / 74.66 | 68.67 / 66.20 |
- Mask 18 gives no prefill speed: the gain of N2 comes from the GDN in-projection and the QSA qkv.
- Quality metrics do not order consistently: mask 18 changes the fewest numbers, yet has the worst 4k KLD and the worst 512 top-1, and at the same time the best
  512 PPL ratio and max KLD. With every NPU call verified more accurate than the GPU path, this points at the metric's sensitivity (765 positions, heavy-tailed
  per-position KLD) rather than a systematic NPU error. The gate as defined is failed by both NPU variants; deciding needs error bars: a paired per-position
  comparison (GPU and NPU prefill passes on the same positions in one process).

### NPU step N2: paired full-model check (2026-12-09 18:42, fresh boot after an automatic reboot; scripts/test-full-n2-pair.sh, logs/moe/quality/q4e-vs-exact-n2-pair.log)
One process, every KLD file scored twice on the same positions: batched prefill with the NPU (all classes) and with the NPU off (Q4E_KLD_PAIR). Both passes reproduce
the separate runs bit for bit (NPU 0.021471, GPU 0.016750 at 512; 0.054418 / 0.052702 at 4k). Per-position values: logs/moe/quality/n2pair-*.tsv.
| | 512 vs exact F16 (765 positions) | 4096 vs llama.cpp Q4 (4094 positions) |
|---|---|---|
| mean KLD NPU / GPU (+- standard error) | 0.021471 +- 0.003691 / 0.016750 +- 0.001959 | 0.054418 +- 0.002949 / 0.052702 +- 0.002544 |
| paired mean difference NPU - GPU, bootstrap 95 % | +0.004721 +- 0.002711, +0.000458 .. +0.010711 | +0.001716 +- 0.002421, -0.002982 .. +0.006737 |
| median per-position difference | 0.000000 | 0.000000 |
| positions where NPU / GPU is lower (sign test) | 377 / 388 (z +0.40) | 2061 / 2033 (z -0.44) |
| median KLD NPU / GPU | 0.00128 / 0.00131 | 0.00283 / 0.00280 |
| share of the mean difference from the 10 largest positions | +0.004185 of +0.004721 | +0.001908 of +0.001716 |
| largest single position | chunk 0 pos 491: NPU 1.805, GPU 0.0002 (+0.00236 on the mean) | +0.00098 on the mean |
| top-1 right only on NPU / only on GPU | 12 / 17 | 96 / 124 |
- At 512 tokens the whole gap is a handful of positions where the next-token distribution flips (half of it one position); the body of the distribution is
  unchanged (median, 90th percentile 0.0447 vs 0.0453, sign test even). At 4k the difference is inside the interval. No systematic quality loss from the NPU.
- The 4k top-1 flips lean to the GPU (96 vs 124, z ~1.9): the 4k reference is llama.cpp Q4 with int8-rounded activations, which the GPU int8 path shares.
- The gate (PROTOCOL.md: mean KLD <= 0.0183, top-1 >= 95.16 % on these 765 positions) is still formally failed by the NPU run (0.02147): with this heavy-tailed
  per-position KLD a single flipped position moves the mean by up to 0.0024, i.e. the gate's resolution is coarser than the N2 effect. Q4E_NPU stays opt-in
  until the user decides (accept on the paired evidence, or a gate with more positions / a paired test).
- Leak: Unevictable 0.59 -> 3.95 GiB after this run (no further full run this boot).

### NPU path on by default (2026-12-09, user decision; logs/moe/n2/l16-default.log, l16-npu0.log)
build-llm-vk/q4e is now built with the NPU path whenever build-npu/dsp exists (scripts/build-q4e.sh; NPU=0 = GPU-only build) and uses it unless Q4E_NPU=0;
ADSP_LIBRARY_PATH defaults to <exe dir>/../build-npu/dsp, Q4E_DMABUF is set automatically, any NPU failure falls back to the GPU. The chat server
(moe/server/q4server.py, q4e --serve) gets it too (stdout goes to the log before the NPU starts). 16 layers, 3000-token prompt, clocks not pinned:
default 184.03 tok/s prefill ("npu: on", 612 matmuls) vs Q4E_NPU=0 169.59 tok/s; MTP ids identical in both. Exception recorded in PROTOCOL.md.

### MoE step 38: two-stage output layer (2026-12-09; 16 layers logs/moe/lm4/, full model scripts/test-full-s38.sh -> logs/moe/quality/q4e-vs-exact-s38.log)
A 4-bit copy of output.weight (q4_0p, least-squares fp16 scale per 32 weights, built at load in 7 s, +286 MB GPU) gives approximate logits; on the GPU, argmax,
a histogram picks the widest margin d <= D whose rows fit the list capacity, the listed rows are recomputed exactly by q8_0p_gemv_idx (same per-row
arithmetic as q8_0p_gemv: rescored values bit-identical, checked), and the host takes the best one only if it provably beats every row off the list
(exact < A - d + E, E = 1.5 against a measured max |approx - exact| of 0.82); otherwise the exact full head. Serve-mode sampling (top-k / temperature /
top-p) reproduces sample() over the list when the same top-k order and top-p cut can be shown, else exact head + sample(); RNG use is identical.
| check | step 38 (NPU default + L) | N2 run (NPU, exact head) |
|---|---|---|
| 512 vs exact: prefill / decode KLD | 0.021471 / 0.007999 | 0.021471 / 0.007999 (identical: KLD positions use the exact head) |
| 4096 vs llama.cpp: prefill / decode | 0.054418 / 0.052951 | identical |
| generated ids, 5 prompts x 128 x plain + MTP (1280) | identical to the N2 run | - |
| plain decode / MTP, 5 prompts (clocks NOT pinned) | 13.72 / 15.96 tok/s | 13.21 / 15.71 (+3.9 % / +1.6 %) |
| prefill 3000 / 10,000 | 74.56 / 71.46 tok/s | 77.65 / 74.66 (not touched by L; unpinned clocks) |
| head picks | 1307, candidates mean 2.1 / max 21, 0 fallbacks, 0 not provable | - |
| lowest MemAvailable | 2.83 GiB | 3.17 GiB |
16 layers (flat logits, the hard case): greedy 8 / 134 picks fell back, sampled 11 / 121; decode 27.09 -> 29.52, MTP 22.48 -> 24.12 tok/s; serve-protocol tokens
(temperature 1.0 / top-k 20 / top-p 0.95 seed 7, greedy) identical with Q4E_LM4=0 and 1. Q4E_LM4=0 = exact head; Q4E_LM4_CHECK=1 counts misses (0 on 16 layers).

### Step C0 + C (part 1): 6-bit dense weights (2026-12-09, user decision "做 C"; logs/moe/c6/, synthetic kernel tests via port/test/q8gemv_test.c / q8i8_test.c)
Format q6_0p (port/q6_0p.h): 256 weights = 208 bytes (8 fp16 scales, low-nibble plane, interleaved 2-bit high plane so that one AND/OR per 4 weights
rebuilds the bytes u = q + 32; sum q*x = sum u*x - 32 sum x). Requantized from the Q8_0 rows at load (least-squares scale per 32, 8 threads, 4.3 s for 16
layers, never written to disk); relative error energy vs the Q8_0 weights 6.1e-4.
| kernel (synthetic, 8 rotating weight copies) | q6_0p | q8_0p |
|---|---|---|
| GEMV 12352 x 2048 (config 8 8 128 4) | 382 us, 53.7 GB/s | 483 us |
| GEMV 2048 x 4096 | 155 us, 44.1 GB/s | 185 us |
| 2-vector GEMV (MTP verify) | bit-identical per vector to the 1-vector kernel | - |
| int8-dot GEMM, 8 tokens, 12352 x 2048 | 934 us (PASS vs same-quantization reference) | ~825 us |
C0 gate (6-bit GEMV >= ~52 GB/s) passed. Engine (Q4E_DENSE6=1, off by default): GDN in-projection, QSA qkv and both out-projections of the 40 main layers
(74 % of the dense Q8_0 bytes; the HC, shared-expert and MTP-block weights stay Q8_0: their kernels would need more image slots, 63 of 64 used).
The NPU has no q6_0p dequantizer yet, so these prefill matmuls run on the GPU when the format is on.
16 layers, GPU only (KLD vs the Q8_0 engine's own decode path, a smoke test only): q6 decode 0.004959, q6 batched 0.005702; the Q8_0 int8 batched path is
0.004402 from the same reference. Plain decode 31.96 -> 33.11 tok/s (+3.6 %, unpinned; about half the plan's +9-13 %, which assumed all dense tensors).
Next: full-model KLD and speed (scripts/test-full-c6.sh) in a fresh boot.

### Step C (part 2): full model with 6-bit dense weights (2026-12-09, logs/moe/quality/q4e-vs-exact-c6.log, scripts/test-full-c6.sh; unpinned clocks)
Q4E_DENSE6=1 against step 38 (logs/moe/quality/q4e-vs-exact-s38.log), same build otherwise (NPU prefill on; the 6-bit matmuls stay on the GPU):
| | step 38 (Q8_0 dense) | step C (6-bit dense) |
|---|---|---|
| decode KLD / top-1, 512 ctx (vs exact) | 0.007999 / 97.778 % | 0.015933 / 95.163 % |
| batched prefill KLD / top-1, 512 | 0.021471 / 95.163 % | 0.020373 / 94.902 % |
| decode KLD / top-1, 4k | 0.052951 / 93.698 % | 0.075798 / 92.501 % |
| batched prefill KLD / top-1, 4k | 0.054418 / 93.258 % | 0.072321 / 92.672 % |
| plain decode, 5 prompts x 128 | 13.72 tok/s | 14.87 tok/s (+8.4 %) |
| MTP decode | 15.96 tok/s | 16.74 tok/s (+4.9 %), ids identical to plain |
| prefill 3k / 10k | 74.56 / 71.46 tok/s | 64.04 / 62.06 tok/s (-14 / -13 %: those matmuls left the NPU) |
Requantization 11.8 s at load, relative error energy 6.5e-4. Lowest MemAvailable 2.27 GiB (2.83); Unevictable after the run 0.64 -> 2.80 GiB.
Verdict: the decode KLD doubles (0.008 -> 0.016, top-1 at the 95.16 % gate; the plan estimated 0.010) for +4.9 % with MTP, and prefill loses 13 %
until the DSP gets a q6_0p dequantizer. Q4E_DENSE6 stays off by default; switching it on is the user's call.

### Prompt-lookup drafts (2026-12-09, idea from the EwokOS llm LLM_SPEC; logs/moe/lookup/; unpinned clocks)
Q4E_LOOKUP=1 (default off; also in serve mode): the longest earlier occurrence (>= 3 tokens, most recent on ties) of the last tokens proposes the next
token. It replaces the MTP draft when the MTP confidence is below the 0.5 gate (instead of a plain step), or, with Q4E_LK_OVR=N (default 8), when a match
of >= N tokens disagrees with the MTP draft. Same 2-token verify, so the output is plain decode; nothing is stored anywhere but the token array in RAM.
Prompts (moe/tools/lookup_prompts.py): rename a function in a 40-line Python file, edit a JSON config, add a column to a table (all re-emit the input),
a prose control; the full-model set adds the three short step-32 chat prompts. ids identical to plain decode in every run.
| | plain | MTP | MTP + lookup |
|---|---|---|---|
| 16 layers, 4 prompts x 256 (smoke test: the cut model's text is not real) | 31.12 | 28.81 (23 % accepted) | 30.39 (46 %) |
| full model, 7 prompts x 256 | 14.31 | 17.07 (80.1 %) | 17.15 (80.8 %) |
| full model, Python edit / JSON edit | 14.46 / 14.64 | 18.14 / 18.34 (99.2 / 96.9 %) | 18.16 / 18.31 |
Verdict: no gain on the full model (+0.5 %, noise): the MTP head already drafts copied text at 97-99 % acceptance, and lookup only helps where MTP
is unsure, which on real text is rarely where a copy exists. Raising the gain would need several drafted tokens per verify (multi-step GDN rollback).
Kept in the code, off by default. Full run: Unevictable 0.55 -> 6.19 GiB (the known leak).

### IQ3_S / IQ2_XS GGUFs and the Pi LoRA (2026-12-13; logs/moe/iq/; unpinned clocks)
Files: AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF AD-IQ3_S and AD-IQ2_XS (2 shards each, shard 2 = the shared PLE table; scripts/fetch-iq-models.sh,
SHA-256 checked). Expert types (corrected 2026-12-13 from the GGUF headers): IQ3_S file = IQ3_S gate/up + IQ4_XS down (30 layers), IQ4_XS
gate/up + Q4_K down (10 layers), dense Q8_0, MTP block Q8_0; IQ2_XS file = IQ2_XS gate/up + IQ2_S down (30), IQ2_S gate/up + IQ3_XXS down (10),
dense Q6_K (1.43 G weights) + Q5_K (0.34 G, the hc_* tensors; converted to Q8_0 at load, 0.7 s), MTP block Q4_K.
Engine: IQ experts are transcoded at load (2-9 s, 8 threads) to "q4x" (port/iq_repack.h): 4-bit codes whose int8 grid values decode with integer ops
only, per-16 int8 multipliers, fp16 d per block (4.56 bits per weight on the GPU, so the two files take the same GPU memory: 17.1 GiB of experts
vs 19.1 GiB for Q4_K_M). Kernel history (port/test/iqmoe_test.c, gate+up K 2048, 8 experts, us per launch): float decode ~10 GB/s, int8 + grid
tables in shared memory ~13 GB/s, q4x lookup-free 219-246 us (~43 GB/s; Q4_K reference ~61 GB/s); IQ4_XS kvalues from 4 registers 284 us
(shared table 823 us). All five kernels match ggml's dequantizers (rel 1e-7).
Full model, one process each, 24 GiB heap, --ctx 12288, `--mtp --kld kld-exact-512.bin --kld-both --prompts logs/moe/attn/prompts-s32.ids --gen 128`
(logs/moe/iq/iq3s-full.log, iq2xs-full.log); llama.cpp CPU on the same file with `llama-perplexity --kl-divergence` against the same exact logits
(logs/moe/iq/llama-*-vs-exact.log):
| vs exact (Q4_K_M weights in F16), 765 positions | mean KLD | same top-1 | PPL (exact 2.2660) |
|---|---|---|---|
| IQ3_S llama.cpp CPU | 0.0616 | 91.24 % | 2.327 |
| IQ3_S q4e decode / batched prefill | 0.0591 / 0.0564 | 91.37 / 91.77 % | 2.325 / 2.346 |
| IQ2_XS llama.cpp CPU | 0.1703 | 88.11 % | 2.553 |
| IQ2_XS q4e decode / batched prefill | 0.1745 / 0.1708 | 88.37 / 89.15 % | 2.620 / 2.614 |
| (Q4_K_M q4e decode, step 32) | 0.0079 | 97.78 % | |
The engine matches llama.cpp on both files (differences within the +/- 0.006 / 0.013 error of the KLD). Note the reference is exact arithmetic on
the Q4_K_M weights, so these KLDs measure the IQ files against Q4_K_M, not against the BF16 model.
| 5 prompts x 128 tokens (step-32 set) | plain tok/s | MTP tok/s (accepted) | prefill 3k / 10k tok/s |
|---|---|---|---|
| IQ3_S | 13.41 | 15.00 (69.5 %) | 43.4 / 41.7 |
| IQ2_XS | 13.73 | 15.61 (69.9 %) | 45.9 / 44.7 |
| (Q4_K_M step 32) | 13.06 | 15.82 (73.2 %) | 66.1 / 54.2 |
MTP ids identical to plain decode on every prompt. Decode is Q4_K_M speed (the GPU reads q4x at 4.56 bpw); prefill is 20-30 % slower because the IQ
experts have no grouped int8 prefill kernel yet (per-token GEMVs). Lowest MemAvailable 3.9 / 4.3 GiB; Unevictable after the runs +0.5 / +1.7 GiB.
The engine's start-up memory estimate now scales with the expert bytes (IQ files: need 21.9 instead of 23.45 GiB; IQ3_S did not start before).
Pi LoRA (AtomicChat/Qwen4-35B-A3B-Pi-LoRA step 070, rank 8, alpha 16): only blk.39 attn_q / attn_v; `--lora` merges it into the Q8_0 weights at load.
llama.cpp CPU, IQ2_XS: PPL 2.5534 -> 2.5502, KLD vs exact 0.1703 -> 0.1700 (a harness adapter: general text barely changes). q4e: merged into
both tensors (server log), chat output normal; q4e vs llama.cpp with the LoRA NOT compared numerically.
Regression: Q4_K_M, 16 layers + MTP, 3 prompts x 32 tokens: ids identical to the previous engine (HEAD build).

### Why the IQ files were not faster, and the IQ speed work (2026-12-13/14; logs/moe/iqspeed/; unpinned clocks)
Bytes per decoded token (GGUF headers, scratchpad ggufbytes.py): dense 1.80 G weights = 1.92 GB as Q8_0 in all three files as the engine
loaded them (IQ2_XS: its Q6_K/Q5_K inflated to Q8_0), active experts 0.64 GB (Q4_K_M) vs 0.42 / 0.30 GB in the IQ3_S / IQ2_XS files but
0.57 GB on the GPU (q4x, 4.56 bpw; codebook lookups ran at 10-13 GB/s on Adreno 690). 16-layer profile: experts ~21 % of decode time, dense
Q8_0 ~48 %, lm head ~15 %. So decode could at most tie; prefill was 20-30 % slower because only the K-quants had expert-grouped int8 GEMMs.
Changes (commit 55a8e4e + this one):
- Decode IQ GEMV v2 (gen_iq_moe.py): rows per lane group, reduce-scatter, AccSat dots; IQ3_S gate+up 234 -> 193 us (16 layers).
- Grouped IQ prefill GEMMs (gen_iq_moe_g.py): codes decoded once per block per token group; per-type R:NT. 1024-token prompt, 5 layers,
  ms per launch: iq3_s gate+up 63.9 (R=2) -> 36.8 (R=4) vs moe_q4_gu_i8 40.1; iq4_xs gate+up 84, down 51.5; iq2_xs 61, iq2_s 59 / 42,
  iq3_xxs 42 (K-quant references: q5 gate+up 46, q5 down 38, q6 down 33). Tried and slower: XPRE (2-10x), decoded words in LDS (+50-65 %),
  NT 6-16, R=4 for decoded types (spills); TH 64-256 makes no difference (ALU-bound). Grouped Q4_K down added (IQ3_S file layers 0-9).
- 6-bit dense (Q4E_DENSE6) on by default for both IQ files: IQ2_XS requantized from its raw Q6_K/Q5_K (rel. error energy 3.3e-4), IQ3_S
  from Q8_0 (6.5e-4); with the NPU on, Q8_0 copies stay for the NPU prefill (+1.27 GiB). Off for Q4_K_M (step C: KLD 0.008 -> 0.016).
Full model, one process each, same command as the 2026-12-13 table (logs/moe/iqspeed/full-*.log; IQ2_XS on boot 13 Dec, others 14 Dec):
| 5 prompts x 128 tokens, vs exact | plain tok/s | MTP tok/s (accepted) | prefill 3k / 10k | decode KLD / top-1 | prefill KLD | lowest MemAvailable |
|---|---|---|---|---|---|---|
| Q4_K_M | 13.88 | 16.05 (73.7 %) | 73.8 / 74.5 | 0.0080 / 97.78 % | 0.0215 | 2.58 GiB |
| IQ3_S before (13 Dec) | 13.41 | 15.00 (69.5 %) | 43.4 / 41.7 | 0.0591 / 91.37 % | 0.0564 | 3.9 GiB |
| IQ3_S, Q8_0 dense | 13.84 | 15.72 (71.4 %) | 71.1 / 67.5 | 0.0567 / 90.59 % | 0.0552 | 4.43 GiB |
| **IQ3_S default (6-bit dense)** | **14.71** | **16.67** (75.0 %) | 71.0 / 67.0 | 0.0573 / 91.63 % | 0.0552 | 2.88 GiB (started with 1.7 GiB leaked) |
| IQ2_XS before (13 Dec) | 13.73 | 15.61 (69.9 %) | 45.9 / 44.7 | 0.1745 / 88.37 % | 0.1708 | 4.3 GiB |
| **IQ2_XS default** | **14.83** | **16.76** (73.5 %) | 68.1 / 64.9 | 0.1731 / 88.63 % | 0.1781 | 3.85 GiB |
(llama.cpp CPU on the same files: IQ3_S 0.0616, IQ2_XS 0.1703.) MTP ids identical to plain decode on every prompt. The 6-bit dense costs IQ3_S
+0.0006 KLD (within the +/- 0.006 error) for +6 % decode. Decode is now 6-7 % (plain) / 4 % (MTP) faster than Q4_K_M; prefill of short
prompts ties, 3k/10k prompts are 4-13 % slower (the decoded IQ types still cost more ALU per token than K-quants). The rest of the decode
time (dense, lm head, attention) is the same for all three files, so smaller expert codes cannot buy more on this engine.
Leak: the IQ2_XS full run left Unevictable 0.61 -> 2.80 GiB (reboot); on 14 Dec 0.61 -> 1.70 -> 0.06 (released during the next run) -> 1.92.
Chat server: IQ3_S at 8k context ready in 40 s, 15.9-16.2 tok/s on two Fast replies (logs/moe/iqspeed/server-run-20261214.log; screenshots docs/wechat/iq-models.jpg, iq-chat.jpg).
