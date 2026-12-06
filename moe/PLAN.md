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
