# Qwen4-35B-A3B on KUDA/Turnip — measured facts and plan (2026-12-06)
Target file: `Qwen4-35B-A3B-Uncensored-AD-Q4_K_M.gguf` (huggingface.co/AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF), **38,576,714,016 B (35.9 GiB)**,
NOT downloaded yet (needs the user's per-action approval with this size). Only the first 32 MiB (GGUF header, `moe/header32M.bin`, parsed by `moe/gguf_hdr.py`) was fetched.

## 1. What the model is (from the GGUF header + pinned llama.cpp `src/models/qwen4exp.cpp`, `conversion/qwen4exp.py`)
Arch `qwen4exp` — NOT a plain Qwen MoE. 41 layers (+1 MTP/nextn block), embd 2048, vocab 248320, ctx 1M (rope base 1e7, M-RoPE sections 11/11/10/0, rope dim 64).
- 30 layers GatedDeltaNet-style linear attention ("recurrent"; ssm conv 4, state 128, groups 16, time-step rank 32, inner 4096) + 11 full-attention layers (every 4th; 16 q heads, 2 kv heads, head dim 256, q/k norm).
- The 11 full-attn layers have a "QSA" sparse-attention indexer (4 heads, key 128, top_k 2048, compress ratios) -> graph builders `build_qsa_sel`, `build_attn_qsa`, `build_inp_kpool`.
- Hyper-connections (4 streams, low-rank 256): per layer `hc_attn_*`/`hc_ffn_*` down/up/inject matrices (Q8_0, 8192-wide) -> `build_hc_mix`, `build_hc_combine`; output HC head.
- FFN: 256 routed experts, 8 used, softmax gating + weight norm, expert FFN dim 512; plus 1 shared expert (dim 512) with a sigmoid gate (`ffn_gate_inp_shexp`).
- PLE n-gram hash embedding: `per_layer_token_embd.weight` [128 x 160,003,584] Q5_0 = **14.08 GB**; each token gathers 16 heads' rows (row = hash(last 3 tokens) % head_vocab + head_offset; host-side int64 hash with xor/mul constants from `ple.layer_multipliers`). Rows are 88 B.
- MTP (nextn) head: `blk.nextn.*` (eh_proj, enorm/hnorm, own hc head) — usable for speculative decoding. Vision tower is separate (not needed).
## 2. Bytes (exact, from the tensor list)
| group | size | per token read |
|---|---|---|
| PLE table | 14.08 GB | 16 rows x 88 B (random 4 KiB-class reads) |
| routed experts (Q4_K/Q5_K gate+up mostly, Q5_K/Q6_K down, 1 layer Q8_0) | 21.35 GB (one expert = 0.72 MB gate/up, 0.86 MB down) | 8/256 -> **0.667 GB** |
| dense / always-on (attn, ssm_out, qkv_gate, hc matrices, shexp, router F32, lm_head) mostly **Q8_0** | 3.1 GB incl. 0.54 GB lm_head | **2.60 GB** |
| token_embd Q8_0 | 0.54 GB | one row |
Per-token bytes 3.27 GB -> roofline 18.1 tok/s at 59.3 GB/s, 14.1 at 46 GB/s (all resident). The Q8_0 dense part is 80% of the traffic: a fast Q8_0 GEMV matters more than the expert kernels.
## 3. Hard constraints measured on this board
- Vulkan device-local heap = **23.02 GiB (budget 22.79 GiB = 24.47 GB)**; RAM 30 GiB. Non-PLE weights are 24.4 GB -> they do **not** all fit in the GPU heap. Expert tiering is mandatory, not optional.
- SSD (Samsung PM9C1a, PCIe3 x4): O_DIRECT random reads of expert-sized 768 KiB chunks = **3.2 GB/s** at queue depth >= 4 (1.06 GB/s at QD1); 4 KiB random = 160 k IOPS (0.66 GB/s). (`moe/ssd_bench.txt`)
  => all-cold experts cost 0.667 GB / 3.2 GB/s = 0.21 s/token (4.8 tok/s floor). Hit rate h in a RAM/GPU expert cache gives roughly 1/(0.0 + (1-h)*0.21 s + 0.18 s dense) tok/s (dense part 2.6 GB / 46 GB/s = 0.057 s; so with h=0.8 expected ~ 9-10 tok/s, h=0.9 ~ 12).
- Engine today has no MoE, no Q8_0/Q5_K GEMV, no gated-delta-net, no HC, no PLE, no top-k router (grep: 0 hits for expert/moe/router).
- KUDA backend limits: BDA addressing (fine for >128 MiB tensors), 1 command buffer per step with a barrier per dispatch.
## 4. Design
Memory tiers: (T0) GPU heap ~18 GB: dense weights (3.1 GB) + KV/state + **expert cache** (~15 GB = ~60% of the experts, slot = one expert's gate+up+down, ~2.3 MB); (T1) page cache (RAM, whatever is left, ~4-6 GB) + (T2) SSD via O_DIRECT/pread into a host-visible staging buffer. PLE table never leaves the file: pread 16 x 88 B per token (async, overlapped with layer 0).
Expert streaming: after the router of layer L, the host reads the 8 expert ids (one small readback = stall per layer; alternative: keep the router result on device and let the GPU kernel index a slot table, with misses resolved by a host thread polling a mapped flag). Simplest first version: split each layer into (attn+router) submit -> read ids -> issue missing-expert preads (parallel, QD 8) -> submit expert GEMVs. Better: predict next-layer experts from this token's history/popularity and prefetch while computing; keep a popularity-pinned set (profile routing on a corpus).
Speculation: MTP head / prompt-lookup n-gram drafting amortize the 2.6 GB dense reads (verify 2 tokens = 2.6 + ~1.3 GB vs 5.2 GB). Useless when SSD-bound (more distinct experts per step), valuable when experts are cache-resident.
## 5. Work plan (each step validated against llama.cpp CPU `qwen4exp` on the same GGUF — needs the full file; the CPU run will page-thrash at 38 GB on 30 GiB RAM, expect < 1 tok/s, use short teacher-forced runs and `ref_greedy`-style tools)
 0. (user) approve + download the 38.58 GB GGUF; sha256 it. Build/verify llama.cpp CPU supports qwen4exp (pinned commit has it).
 1. GGUF loader: Q8_0, Q5_0, Q5_K, BF16, F32 tensors; 3-D expert tensors; mmap/pread based, no full load. Tokenizer `qwen4` pre-tokenizer (gpt2 BPE, 248k vocab) — check engine tok.c.
 2. Kernels (Vulkan, native GLSL where the author's generator does not apply): Q8_0 GEMV (priority 1, dense), Q5_K GEMV, expert-indexed Q4_K/Q5_K/Q6_K/Q8_0 GEMV (8 experts per dispatch, expert ids from a device buffer), router F32 GEMV + softmax top-8, gated-delta-net step (conv1d + state update), HC mix/combine, QSA indexer + compress, PLE gather+dequant Q5_0.
 3. Dense-only milestone: run layers with shared expert only -> compare per-layer hidden states against llama.cpp (cb() tensor dumps), bit-level tolerances like round 2.
 4. MoE with all experts resident in a mmap'd region on a reduced layer count (first N layers) to validate routing; then the tiered cache + SSD streaming; then MTP speculation.
 5. Tune: Q8_0 GEMV ksplit/TH sweep with the round-1/2 methodology (`scripts/vk-gen.sh`, KUDA_VK_PROF), expert GEMV for tiny matrices (512x2048).
## 5b. Progress
See notes/q8b-handoff.md "MoE progress log" and the last two sections of RESULTS.md: Q8_0 GEMV (50-54 GB/s) and expert-indexed Q4_K GEMV (37/30 GB/s) are done on synthetic data.
## 6. Risks / unknowns
- HC/QSA/GatedDeltaNet are ~1500 lines of reference graph; every op needs a kernel + a numeric check. Budget: multi-session.
- Heap 22.79 GiB budget is shared with KV, scratch, the desktop's GPU use; expert cache must be sized at runtime from vkGetPhysicalDeviceMemoryProperties2 budget.
- Whether a host mmap'd file range can be imported as GPU memory (VK_EXT_external_memory_host / msm userptr) — would let the OS page cache back the expert cache with no copy. Untested.
- CPU reference speed for validation; a smaller sibling checkpoint would help but none is known.

## MTP speculative decoding on KUDA (design, 2026-12-06)
Facts: MTP block = blk.40 (QSA attention + hyper-connections + MoE with Q8_0 experts, 0.86 GB; dense part ~45 MB) + nextn.{eh_proj (4096->2048 Q8_0), enorm, hnorm (8192), hc_head_*}; logits through the shared output.weight (540 MB).
Graph (llama.cpp qwen4exp.cpp graph_mtp): h = main-model residual after layer 39 (hc-wide, 4x2048, before the output HC mix); e = token_embd(next token);
x_s = eh_proj([rms(e)*enorm ; (rms over all 8192 of h)*hnorm]_s) for each of the 4 streams; then one QSA layer (own KV cache) with hc mix/combine, MoE FFN; h' = residual (input of the next draft step); head = hc mix with nextn.hc_head_* -> output.weight.
Acceptance measured with llama.cpp CPU (`llama-speculative-simple --spec-type draft-mtp`, greedy, logs/moe/mtp/): see RESULTS.md step 15.
KUDA plan:
1. Load blk.40 + nextn tensors. Experts: new expert-indexed Q8_0 GEMV (gen_q8_0p.py + ids indirection, same ABI as q4k_moe_gemv), resident if MemAvailable allows (footprint 21.6 -> ~22.5 GiB, heap budget 22.79 GiB); fallback: transcode the MTP experts to Q4_K at load (drafts are verified, so this only lowers acceptance, never output quality).
2. Draft step: one layer + head = ~1/40 of the layer work + lm_head GEMV (9.25 ms, the dominant cost; later: fp16/int8 GEMM or a partial-vocab draft head, again lossless).
3. Verify: the k+1 tokens [last, d1..dk] through step_batch with lm_head for every position as one int8 GEMM (weights read once).
4. Rollback of recurrent state on rejection: gdn_delta_b / gdn_pre_b write the per-token GDN state and conv state into a ring of k+1 slots (30 layers x 2.1 MB per slot); after acceptance the slot of the last accepted token becomes the live state. Attention KV needs no rollback (positions are overwritten).
5. Lossless check: generated ids with MTP == ids of the same engine without MTP but with the batched verify numerics; plus the KLD gate (PROTOCOL.md).
Expected (estimate, to be measured): d=1 at ~95 % acceptance -> ~1.95 tokens per verify(2) step ~ 1.2x a decode step + 1 draft -> ~1.4x decode speed.
Blocker found 2026-12-06: each full 40-layer run leaks ~8 GiB of GPU memory in the kernel driver (LOG.md), so only one full-model run fits per boot. Before MTP work: find the size threshold of the leak on a fresh boot (--layers 32/36/40) and/or run several jobs in one process.

## Optimization plan after step 32 (2026-12-08): every open option, reranked
Baseline (step 32, full model + MTP + draft vocabulary): plain decode 13.06 tok/s (a plain step is 72-74 ms at short context), MTP 15.82 tok/s (verify 104 ms, draft 7.8 ms, 73 % accepted);
prefill 66.1 tok/s at 3k tokens, 54.2 tok/s at 10k (10k time to first token 184.6 s prefill + 11.5 s MTP catch-up).
Quality: decode KLD 0.0079 / top-1 97.78 % (room to the 0.0183 / 95.16 % absolute gate); batched prefill 0.0174 / 95.163 % (on the edge of both).

### Decode budget per plain step (40 layers, scaled from the 16-layer decode profile, logs/moe/q4e-decode-prof-16l-s22.log)
| part | ms | GB/s now | note |
|---|---|---|---|
| lm_head 248320 x 2048 Q8_0 | 9.0 | 60 | at the bandwidth ceiling; only fewer bytes help |
| GDN qkvz 12352 x 2048 (30x) + QSA qkv 9216 x 2048 (10x) | 17.4 | 58 | at the ceiling |
| out-projection 2048 x 4096 (40x) | 8.6 | 41 | 169 us alone, 216 us after gdn_delta's 2 MB state write-back |
| routed experts gate+up / down (40x) | 13.8 | 50 / 39 | step 20 kernels |
| HC down-inject (80x), hc_gate_mix (81x), shared expert, F32 router, small ops | ~17 | 35-47 | about 1000 dispatches per step |
| GDN state update, attention (short context), PLE on the host | ~4 | | QSA attention grows to ~6 ms at 8k context |

### Found while ranking: the engine does dense attention beyond 2048 tokens, the model does not
qwen4exp's QSA layers (blk 3, 7, ..., 39 and the MTP block 40; compress ratio 4, indexer 4 heads x 128, top_k 2048) attend only to the top 512 pools of 4 cells chosen by a
lightning indexer, plus the incomplete tail (src/llama.cpp/src/models/qwen4exp.cpp build_qsa_sel). Up to 2048 cells this selects every cell, so it equals dense attention,
which is why the 512-token KLD gate never saw it. q4e.c loads no indexer tensors and attends to every cell (its header says "contexts <= 2048 (QSA = dense GQA)").
So for prompts over 2048 tokens (the 3k and 10k tests, the server's 10k document) the engine computes a different function than llama.cpp. The answers looked correct, but the
size of the difference is not measured.

### Ranked options (estimates, not measured, unless marked)
| rank | option | decode | prefill | quality | effort |
|---|---|---|---|---|---|
| 1 | S. QSA sparse selection beyond 2048 tokens: indexer projections, pooled-key cache (GPU memory, ~90 MB at 16k in f16), indexer scores + per-token top 512 pools, attention over the picked cells | 0 below 2k; +5-7 % at 10k (attention 7 -> ~2 ms) | 10k +8-10 %, 16k +15 % (attention cost capped at 2048 keys) | brings the engine to the model's real function past 2048 tokens; checked with a new long-context KLD test | medium-large |
| 2 | L. Two-stage output layer (old option 2, generator written): 4-bit approximate lm_head on the GPU, exact Q8_0 rescoring of the top 64 | +5-6 % (9.0 -> ~5 ms); MTP +4-5 % (verify and draft heads too) | 0 | output equals the exact head unless a true top-k token falls outside the top 64: measured miss rate; KLD runs keep the exact head; frees ~0.25 GiB GPU | small-medium |
| 3 | P. PLE layer on the GPU (n-gram rows are gathered on the CPU before the step; norms, gate, conv1d as kernels; batched in prefill) | +1.5-2 % (0.84 ms host bubble + one sync per step) | +4 % at 10k (per-token GEMV pairs + host work, ~8 s of 185 s) | float instead of the host's double sums; KLD re-run | small-medium |
| 4 | C. Dense weights Q8_0 -> 6-bit (converted at load in RAM, never a file on the SSD) | +11-13 % (-0.46 GB/token, if the 6-bit GEMV reaches ~55 GB/s); MTP ~+10 % | -5 to +5 % | decode KLD ~0.0079 -> 0.010-0.012 (passes); batched prefill ~0.0174 -> ~0.019-0.021 likely FAILS the absolute gate -> needs Q first or your decision; frees ~0.46 GiB GPU | medium-large; 1-day microbench first (the 6-bit expert kernels run at only 39 GB/s; if dense 6-bit is that slow, C gains nothing) |
| 5 | Q. Prefill numerics margin: find the GEMMs whose int8 activations cost the most KLD, run those with finer or fp16 activations | 0 | -2 to -5 % | prefill KLD and top-1 back under the gates with margin; unblocks C | medium |
| 6 | A. NPU prefill (Hexagon V68 HMX, strongtz/llama.cpp sc8280xp-v68 as reference) | 0 | x1.7-3 (fork's numbers on other models, not ours) | fp16 activations may lower prefill KLD | weeks; needs the Hexagon SDK (your Qualcomm account or a Docker install); 1-day feasibility test first; does not touch q4e.c, so it can run in parallel |
| 7 | Decode polish after a fresh 40-layer profile: expert kernels (D, +2-4 %; earlier sweeps found nothing), out-projection after gdn_delta (+1-2 %), fusing small kernels (+2-4 %), F16 router (+1 %, routing can flip), pinned GPU clocks (+0-3 %, needs sudo) | +5-10 % together | small | bit-identical except the router | small each |
| 8 | Grouped Q8_0 expert kernel for the MTP catch-up | 0 | 10k time to first token -2 % (catch-up 11.5 s -> ~7 s) | drafts only | small |
Not recommended: A' (experts to Q4_0: decode quality drops), B (NPU during decode: per-layer sync eats the gain), deeper MTP drafts (-5 to 0 %), fewer experts (quality),
imatrix requantization (needs the ~70 GB original weights), KV or state snapshots on the SSD (user rule: SSD wear), periodic GDN-state snapshots in RAM (RAM too tight now).

### Projection (estimates)
Ranks 2+3+7: plain decode 13.1 -> ~15.5 tok/s, MTP 15.8 -> ~18.5. Adding C: plain ~17.5, MTP ~20.5.
Prefill at 10k: ranks 1+3: 54 -> ~61 tok/s (time to first token 196 -> ~175 s); A would be the only large prefill step (x1.7-3, unproven).

### Order of work (one step = code + 16-layer checks + one full-model KLD/speed run + reboot)
- Step 33 (measure only, one boot): long-context reference from llama.cpp CPU (perplexity --kl-divergence-base, ctx 4096, 2 chunks of a long local text); the engine's KLD against it
  (dense, as now) next to its 512-token distance from llama.cpp; a 40-layer decode profile and host time per step. If the engine is clearly further from llama.cpp at 4k, S moves to step 34.
- Step 34: L (two-stage lm_head) - or S, see step 33.
- Step 35: P (PLE on the GPU).
- Step 36: S (QSA sparse selection; prefill, decode, MTP block and verify path; long-context KLD gate added to PROTOCOL.md with your approval).
- Step 37: 6-bit dense GEMV microbench + offline KLD estimate -> your decision on C (with or without Q first).
- In parallel, only if you get the SDK: A's 1-day feasibility test (V68 matmul speed on our shapes, DSP mapping of GPU buffers).
- Afterwards: the rank 7-8 polish.

### Progress (2026-12-08, later)
Step 33 done (dense vs sparse at 4k: KLD 0.055, so option S went first). Order changed: step 34 = P (PLE on the GPU), step 35 = S (sparse selection): both written, small checks passed
(RESULTS.md), full-model test scripts/test-full-s35.sh NOT run (user: wait for permission). Not written yet: step 36 = L (two-stage output layer), step 37 = 6-bit dense microbench.
Closer look at L: expected gain is about 4 %, not 5-6 %, because choosing the top 64 on the CPU costs part of what the smaller head saves.
Board sharing with the NPU session: scripts/board-lock.sh.

## Whole plan, GPU + NPU (2026-12-08, after the NPU feasibility test)
Inputs: step-32 baseline (decode 13.06 / MTP 15.82 tok/s, prefill 66.1 tok/s at 3k, 54.2 at 10k; prefill KLD 0.01736 / 95.163 % on the gate's edge), steps 33-35 written but not
full-model tested, NPU test (dense Q8_0 matmul x6.9 vs GPU, experts x1.7 at 512-token passes / x5.8 at 2048; NPU only reads its own tile layout).
Facts that decide the shape: (1) prefill time is ~80 % matmuls -> the NPU is the only large prefill lever; decode is memory-bound -> the GPU items are the decode levers.
(2) q8_0p (port/q8_0_repack.h) is row-major units of 256 weights (16 B scales + 256 int8): an HVX kernel can dequantize it straight into fp16 rows and scatter them into
HMX tiles (the fork's hmx_interleave_rows_to_tiles), so the NPU reads the GPU copy and GPU decode stays untouched. (3) Every dalloc() is its own VkDeviceMemory: each weight
tensor can be exported as a dma-buf (VK_KHR_external_memory_fd) and mapped into the DSP (fastrpc_mmap) without a copy; the DSP sees ~3.5 GB at once -> map per layer.
(4) One full-model run per boot (GPU leak); reboots need the user -> everything else is checked on 16 layers or standalone on the NPU.

### Ranked steps (each: code, small checks, then its full-model run in the next free boot)
| # | step | depends on | expected | risk / decision |
|---|---|---|---|---|
| A | full-model test of steps 34-35 (scripts/test-full-s35.sh); commit 33-35 if the gates pass | - | new baseline incl. 4k KLD vs llama.cpp | gates fail -> fix before anything else |
| N1 | NPU plumbing: own DSP library (moe/npu/, built from the fork's MIT HMX/HVX code, hexagon-clang under qemu), dma-buf export of Vulkan memory, DSP map of one layer; measure map/unmap cost per 0.5 GB and DSP read bandwidth from GPU memory | - | go/no-go for sharing | D1: map cost x 40 layers must stay < ~10 % of a pass, else keep layers mapped in an LRU window and use bigger passes |
| N1q | dense matmul from q8_0p on the DSP, standalone on one real layer: speed + error vs fp64 next to the GPU int8-activation error | N1 | x6-7 per dense matmul | D2: if the fp16-HMX error is clearly below the GPU int8 error, prefill KLD gains margin -> Q is not needed and C becomes possible |
| C0 | 6-bit dense GEMV microbench on the GPU (1 day) | - | decides C | D3 (with D2): C only if 6-bit GEMV >= ~52 GB/s and the prefill KLD has room; C changes the dense format, so it is decided BEFORE N2 freezes the DSP dequantizer |
| N2 | dense matmuls of the prefill on the NPU (GDN qkvz, QSA qkv/q, out-projections, shared expert, HC up/down); GPU<->NPU hand-off per matmul via host fences + FastRPC | N1, N1q, D3 | prefill 3k ~66 -> ~95-100 tok/s, 10k ~54 -> ~75 | KLD of the batched path (full run) |
| L | two-stage output layer (4-bit pick + exact Q8_0 rescore of the top 64) | - | decode ~+4 %, MTP ~+4 % | miss rate measured; can be done while waiting for a boot |
| N3 | routed experts on the NPU: HVX dequant from the GPU's Q4_K / Q5_K / Q6_K layouts, token lists from moe_bucket, passes of 1024 (2048 if memory allows) | N2 | prefill 3k ~170-195 tok/s, 10k ~110-118 | memory (below); dequant cost of the GPU layouts vs the fork's tiles |
| C | (only if D3 = yes) dense Q8_0 -> 6-bit in RAM at load, GPU GEMV + NPU dequant | C0, D3 | decode +11-13 %, MTP ~+10 %, frees ~0.46 GiB | prefill KLD gate |
| N4 | GPU/NPU overlap: two half-passes in flight (GPU recurrent/attention part of one while the NPU multiplies the other) | N3 | prefill 3k ~250, 10k ~140 | sync cost |
| P | decode polish (expert kernels, out-proj after gdn_delta, small-kernel fusion, F16 router) and the grouped Q8_0 MTP catch-up | - | decode +5-10 %, 10k first token -2 % | fill-in work between boots |
| Q | finer activations in the worst prefill GEMMs | only if N2/N3 leave the prefill KLD on the edge | KLD margin | probably unnecessary once matmuls run in fp16 on the NPU |

### Memory budget (24 GiB GPU heap; memguard stops the engine below 2.0 GiB free)
Now (ctx 12288, MTP, step 35): lowest free ~2.5 GiB -> ~0.5 GiB headroom. N1/N2: no weight copy, DSP heap + scratch ~0.1 GiB (activations are exported GPU buffers).
N3 with 1024-token passes: GPU batch buffers +~0.2 GiB, DSP expert scratch ~0.1 -> headroom ~0.2 GiB (tight but inside); 2048-token passes (+0.6 GiB) only after C (-0.46) or
fp16 batch buffers. L: the 4-bit head copy (+0.14 GiB) is paid back only if the Q8_0 head moves to host RAM for the rescore. Server default ctx stays 12288 until N3 is measured.

### Test schedule (one full-model run per boot, every run batches KLD 512 + KLD 4k long + speed prompts + MTP ids)
Boot 1 (now): A. Then 16-layer / standalone work: N1, N1q, C0, N2 code, L code. Boot 2: N2 (+ L). Boot 3: N3 (+ C if chosen). Boot 4: N4 + server run.
Board lock (scripts/board-lock.sh take npu|gpu) before every benchmark or model load; release after.

### Progress (2026-12-08, night): step A done
Full-model run of steps 34-35 (RESULTS.md "MoE steps 34-35: full-model run"): 512-token gates pass on both paths (prefill 0.01675 / 95.82 %), MTP ids identical on all prompts,
prefill +4-6 % short / +15 % at 10k. Two open items, both checked on 16 layers / in the next full run before anything else is built on top:
- A1: decode regressed 4-9 % (MTP up to 14 %) against step 32. Attribute it with a 16-layer KUDA_VK_PROF run toggling Q4E_QSA_DENSE=1 / Q4E_PLE_HOST=1, then fix.
- A2: the 4k KLD against llama.cpp (0.055) equals llama.cpp's dense-vs-sparse distance. Q4E_KLD_DENSE=1 (new) adds a dense pass in the same process to the next full run;
  if sparse == dense, the mask has no effect or a wrong selection; then compare the engine's indexer scores with llama.cpp's (dump_tensors, one QSA layer, 3k tokens).

### Progress (2026-12-09): N1 and N1q done (RESULTS.md "NPU steps N1 + N1q")
- D1 = go: GPU memory maps into the DSP without a copy (~5-8 ms per GiB, <= 448 MiB per map, <= 3.25 GiB mapped at once -> per-layer windows).
- N1q: 12288 x 2048 x 512 from q8_0p in 9.0 ms incl. cache maintenance (GPU 34.3 ms, x3.8; the fork with its own layout 4.95 ms). Not x6-7 yet: the HVX dequantization
  (6.7 ms busy) is the bottleneck, HMX 4.5 ms. Ideas before N2 freezes the dequantizer: fewer HVX ops per weight, skip the 25 MB y flush (fp16 outputs, or a buffer the
  DSP maps uncached), let the HMX thread take HVX work while it waits.
- D2 = yes: NPU fp16 matmul error NMSE 1.3e-7 vs 9.2e-5 for the GPU int8 path (720x smaller): the prefill KLD should get margin from N2; Q not needed.

### Progress (2026-12-09): A1 fixed (step 36, RESULTS.md)
The decode regression was the QSA indexer projection on one workgroup per decode token (not PLE). Split-K kernel + shared-memory select: 16 layers back to dense decode speed.
New item from the profile: the batched indexer GEMM is ~12 % of a 10k prefill -> step 37 (tiled GEMM), then ONE full-model run (this boot, no full run yet) for A1 + step 37
+ A2 (Q4E_KLD_DENSE=1).

### Progress (2026-12-09): full run of steps 36-37 + A2 done (RESULTS.md)
Gates pass, ids identical, plain decode total 12.26 -> 13.07 tok/s, MTP 14.23 -> 15.52, 10k prefill 62.4 -> 66.0. A2 closed: engine dense 0.0535 vs sparse 0.0527 vs
llama.cpp dense 0.0550 at 4k -> the selection is not the cause. Next: N2.

### N2 design (2026-12-09, from N1/N1q numbers; not started)
- Call sites: every quant_b + gemm_b pair of the batched prefill (q4e.c: GDN w_qkvzba 12352 x 2048, w_out 2048 x 4096; QSA w_qkv 9216 x 2048, w_o 2048 x 4096; shared
  expert w_gu_sh / w_dn_sh) -> npu_gemm(w, x, ldx, y, ldy, rows, K, B) behind Q4E_NPU=1. Keep on the GPU: HC down (K = HC*E, 260 rows) and up (K = 256, silu/scale
  pre-op), the routed experts (N3).
- Memory: Q4E_NPU=1 implies Q4E_DMABUF=1; map every dense q8_0p weight once at load (40 layers of dense weights ~2.4 GB < 3.25 GiB mapped at once; check how small
  maps pack in the DSP address space first) plus the batch buffers bMIX / bFIN / bGATE / bY / bBO (fp32, exported). No weight copy.
- Sync per matmul: kuCtxSynchronize (GPU done writing x) -> FastRPC call (blocking; y flushed by the DSP) -> next GPU launches. Serial, so the gain is GPU time minus
  NPU time minus ~0.5 ms per call; with the measured x3.8 the dense matmuls (~23 % of a 10k prefill on 16 layers, KUDA_VK_PROF) should save ~15 % of prefill time.
  N4 (two half-passes in flight) removes the serialization later.
- Checks: 16-layer KLD vs the GPU path (expect lower: fp16 activations), then full-model KLD 512 + 4k in the next free boot.

### Progress (2026-12-09): N2 done on 16 layers (RESULTS.md "NPU step N2")
Prefill +7.7-7.9 % (3k / 10k), NMSE vs the GPU path = the GPU's int8 error. Open:
- full-model KLD with the NPU (scripts/test-full-n2.sh) in the next boot - the gate for turning Q4E_NPU on by default;
- K = 4096 out-projections: mb 256 dequantizes the weights twice (split the activation tiles over both VTCM pages, or keep W tiles and loop m inside);
- serialization: kuCtxSynchronize + blocking call per matmul; N4 (overlap the NPU matmul of one half-pass with GPU work of the other) is where the rest is.

### Progress (2026-12-09, after reboot): N2 full-model run - prefill +13 %, 512-token prefill KLD 0.0215 FAILS the gate (GPU 0.0168)
NPU calls are more accurate than the GPU on every check (fp64, all 40 layers, no stale data, no bias); 16-layer KLD vs our decode path shows dense precision does not
set the prefill gap. Q4E_NPU stays opt-in. Before N3/N4: settle in the next boot whether +0.0047 is systematic (Q4E_NPU_MASK=18 full run) or metric sensitivity;
the prefill-vs-exact gap itself points at the int8 expert activations (C / N3 target).

### Progress (2026-12-09 18:55): N2 paired full-model check done (RESULTS.md "NPU step N2: paired full-model check")
512: NPU - GPU +0.0047, 95 % interval +0.0005..+0.0107, but median difference 0, sign test even, 89 % of the gap from 10 positions (half from one). 4k: +0.0017,
interval includes 0. No systematic quality loss; the formal gate is still failed because one flipped position moves its mean by up to 0.0024. Decision for
the user: make Q4E_NPU default (prefill +13 %) on this evidence, or change the gate (more positions / paired test). Next technical steps unchanged: N3 (experts
on the NPU), N4 (overlap), K = 4096 double dequantization.

### Progress (2026-12-09 19:35): NPU prefill on by default (user decision, PROTOCOL.md exception). Q4E_NPU=0 = GPU only.

### Progress (2026-12-09 20:35): step 38 = L done (RESULTS.md "MoE step 38"): ids identical, plain decode +3.9 %, MTP +1.6 % (unpinned), 0 fallbacks on the full model.
Next: full-model serve check of the sampled path (next boot), then P (decode polish from a fresh profile), then N3 / N4.

### Status of every plan item (2026-12-09 20:50, after step 38)
- Done: A, N1, N1q, N2 (NPU prefill, default on), S (QSA sparse selection, step 35), L (step 38), steps 33-37.
- C0 / C (dense Q8_0 -> 6-bit): not done. Expected decode +9-13 %, but decode KLD ~0.008 -> ~0.010 fails the relative gate (<= 1.10 x 0.0080 + 0.0005 = 0.0093);
  passes the user's absolute bar (0.0183). Needs the user's decision before any work.
- N3 (routed experts on the NPU): dropped on measured numbers. HVX dequantization runs at ~3.75 G weights/s (N1q, q8_0p; K-quants are more work), the GPU's
  expert GEMMs at ~89 G weights/s. With 512-token passes each of 256 experts sees ~16 tokens, so every expert weight is dequantized per pass:
  805 M weights per layer -> ~215 ms per layer per pass = ~420 us per token-layer on the NPU vs ~153 us on the GPU (16-layer 3k profile). The NPU only adds
  throughput if it runs next to the GPU (N4), for an estimated +15-25 % prefill after weeks of work (DSP K-quant dequantizers, token lists, concurrent
  GPU/NPU passes). Not worth it now.
- N4 (GPU/NPU overlap) without N3: the NPU is busy ~11 % of a 16-layer prefill (DSP 3.6 s of 32.6 s), so overlap can recover at most ~10 %.
- P (decode polish): fresh 16-layer profile (logs/moe/lm4/l16-decode-prof.log): dense GEMVs at 54-58 GB/s, out-projection 42 GB/s, HC down-inject 39 GB/s,
  expert down 39 GB/s; these shapes were swept before (RESULTS.md GEMV tables); remaining items are worth 1-3 % each.
- Q: not needed (NPU fp16 dense matmuls).
