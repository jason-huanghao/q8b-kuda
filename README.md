# q8b-kuda — LLM inference on the Radxa Dragon Q8B (SC8280XP: Adreno 690 GPU via Mesa Turnip/Vulkan + Hexagon V68 NPU)

Measure-first work in two parts:
1. **`moe/engine/q4e.c` — a from-scratch engine for Qwen4-35B-A3B (qwen4exp, Q4_K_M GGUF, 35 B parameters, 3 B active)** on the Adreno 690
   (Vulkan, native GLSL kernels in `port/native/`) with dense prefill matmuls on the Hexagon NPU (`moe/npu/`), MTP speculative decoding and
   an OpenAI-compatible chat server (`moe/server/`). Runs the 22 GB model on a 32 GB board.
2. A port of the EwokOS **KUDA** library (CUDA-driver-style API + GLSL kernels, upstream <https://github.com/MisaZhu/ewokos>, pinned commit
   `c409974`) to Linux/Vulkan, tuned for Qwen3-4B (headline below). The MoE engine runs on this port.

This repo holds **only my work**; EwokOS, llama.cpp, the Hexagon SDK and the models are fetched at pinned versions with SHA-256 checks
(`scripts/fetch-sources.sh --npu`, `scripts/fetch-models.sh`, `scripts/fetch-refdata.sh`) and are not vendored. **`REPRODUCE.md`** lists every
input, the system versions the numbers were measured on, and the command and log behind each headline result.

Start with `RESULTS.md` (every measurement, with its log under `logs/`), `PROTOCOL.md` (pre-registered quality gates), `moe/PLAN.md` (plan and
status) and `LOG.md` (chronology).

## Qwen4-35B-A3B Q4_K_M (full 40 layers + MTP block, step 38, 2026-12-09; clocks not pinned)
| | this engine | llama.cpp CPU, 8 threads |
|---|---|---|
| decode, plain (5 prompts x 128 tokens) | 13.7 tok/s | 5.9 tok/s |
| decode with MTP speculation | 16.0 tok/s (74 % of drafts accepted) | - |
| prefill, 3000 / 10,000-token prompt (GPU + NPU) | 74.6 / 71.5 tok/s | ~14 tok/s (12-token prompt) |
Quality against exact arithmetic (the same Q4 weights expanded to F16, llama.cpp CPU), 765 positions: decode path KLD 0.0080 / same top-1 97.8 %;
llama.cpp's own CPU Q4 path scores 0.0183 / 95.2 % on the same test. Batched prefill with the NPU: 0.0215 / 95.2 % (accepted exception, see
PROTOCOL.md). MTP and the two-stage output layer are exact: generated ids are identical with and without them.

## Smaller quants: IQ3_S and IQ2_XS (2026-12-14, full 40 layers; clocks not pinned)
`scripts/fetch-iq-models.sh` fetches the AtomicChat IQ3_S / IQ2_XS GGUFs; the chat page switches between the three files (and the Pi LoRA).
| | Q4_K_M | IQ3_S | IQ2_XS |
|---|---|---|---|
| decode plain / MTP (tok/s) | 13.88 / 16.05 | 14.71 / 16.67 | 14.83 / 16.76 |
| prefill 3k / 10k (tok/s) | 73.8 / 74.5 | 71.0 / 67.0 | 68.1 / 64.9 |
| decode KLD vs exact (llama.cpp CPU, same file) | 0.0080 (0.0183) | 0.0573 (0.0616) | 0.1731 (0.1703) |
Why the smaller files are only a little faster (dense weights are ~75 % of the bytes per token; IQ experts run as lookup-free 4-bit codes on
the GPU) and what was changed: RESULTS.md "Why the IQ files were not faster"; article (Chinese): `docs/wechat/iq-article.md`.

**Chat with it:** `bash scripts/serve.sh` (or `--lan` with an API key) starts a web chat page and an OpenAI-compatible API at
`http://<board>:8080/v1` for any client or agent (Hermes Agent, Pi, opencode, the OpenAI SDKs): see `docs/agents.md`.

![chat page](docs/wechat/webchat.jpg)

Main pieces (details and numbers in RESULTS.md):
- unit-planar Q8_0 / Q4_K / Q5_K / Q6_K GEMV and int8 GEMM kernels near the board's ~59 GB/s read ceiling; experts grouped per token or per batch;
- Gated DeltaNet, QSA sparse attention with its lightning indexer, hyper-connections, per-layer embeddings, all on the GPU;
- dense prefill matmuls on the Hexagon V68 HMX, reading the GPU's weights in place through dma-buf (no copy); `Q4E_NPU=0` = GPU only;
- MTP draft head with a reduced draft vocabulary; exact verification;
- two-stage output layer: 4-bit pick + exact Q8_0 rescoring with a proof of exactness (or fallback), also for top-k / top-p sampling;
- memory guard and GPU-leak checks (`scripts/gpu-run.sh`), a raised Turnip heap limit (`port/heapshim.c`).

Build and run (paths assume the checkout at `~/q8b-kuda`; see `notes/q8b-handoff.md`):
```
bash scripts/fetch-sources.sh --npu      # EwokOS (KUDA), llama.cpp, NPU fork, Hexagon SDK at pinned versions
bash scripts/fetch-models.sh             # model files from Hugging Face at pinned revisions (41 GB, SHA-256 checked)
bash scripts/build-vk-ops-turnip.sh      # kernel image build-vk-turnip/ops_vkk.q8b
bash scripts/build-npu.sh                # optional: DSP library (Hexagon SDK 6.7 under src/hexagon-sdk, and the MIT HVX/HMX helpers of
                                         # https://github.com/strongtz/llama.cpp (sc8280xp-v68 port) under src/llama.cpp-npu)
bash scripts/build-q4e.sh                # build-llm-vk/q4e (with the NPU path when the DSP library exists)
gcc -O2 -shared -fPIC -o build-llm-vk/heapshim.so port/heapshim.c -ldl   # Turnip heap above 23 GiB (the server preloads it)
python3 moe/server/q4server.py           # chat at http://127.0.0.1:8080, API at /v1/chat/completions
```

## Headline (Qwen3-4B-Instruct-2507 Q4_K_M, ctx 512, author's protocol, clocks pinned, 5 runs)
| | author (EwokOS native, 8gen3) | this port, untuned | this port, tuned |
|---|---|---|---|
| prefill, 20 tok | 1114 ms | 1365 ms | 559 ms |
| decode, 16 tok | 15.85 tok/s | 13.34 | 17.31 |
| decode, 96 tok | 15.59 tok/s | 13.18 | 17.20 |
Correctness: ~1e-5 max |dlogit| against the engine's own fp64 reference; greedy ids identical across tuning steps; 0 GPU hang events with the shipped image.

## Layout (KUDA port)
- `port/backend_vk.c` — `struct kuda_backend` on Vulkan (buffer device address, push constants, one command buffer per step, `KUDA_VK_PROF=1` per-kernel GPU timing).
- `port/convert_shaders.py` — author's GLSL ES kernels -> Vulkan GLSL 450 -> KVK1 image. `port/gen_gemv_th.py` — GEMV generator with a thread-count parameter.
- `port/turnip-gemv.cfg`, `scripts/build-vk-ops-turnip.sh` — the tuned GEMV variants and image build.
- `port/native/*.comp` — hand-written native Vulkan kernels (split-K flash-decoding attention).
- `port/patches/` — small patches applied to **copies** of the upstream engine (NULL guards, batched prefill, kernel selection). Upstream is never modified.
- `port/test/`, `bench/` — teacher-forced logits tools, llama.cpp CPU reference, bandwidth micro-benchmarks.
- `moe/` — the Qwen4-35B-A3B engine (`engine/`), NPU code (`npu/`), chat server (`server/`), reference implementations (`ref/`), quality prompts (`quality/`).
- `scripts/` — build, pinning, measurement and soak scripts (they assume the checkout lives at `~/q8b-kuda`).
- `logs/` — raw logs behind every number in `RESULTS.md` (large logits dumps are omitted and regenerable).

## Licensing
Apache License 2.0 (`LICENSE`), the license of the upstream EwokOS code that parts of this repo derive from (`port/gen_gemv_th.py`,
`port/patches/*`, the shader conversion inputs). Third-party code that is fetched, not vendored, keeps its own license: EwokOS (Apache-2.0),
llama.cpp and the strongtz V68 port (MIT), the Qualcomm Hexagon SDK (Qualcomm's license; not included, install it yourself).
Models are not included; Qwen4-35B-A3B follows its own license.
Files that contain MIT-licensed material from llama.cpp / the V68 fork are listed with that license in `THIRD_PARTY_NOTICES.md`.

`CLAUDE.md`, `.claude/settings.json`, `OPTIMIZATION_LOG.md` and `notes/` are the working notes of the Claude Code sessions that did this work
(rules, automatic-reboot handoff); they are kept for the record.
