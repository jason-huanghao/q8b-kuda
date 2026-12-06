# q8b-kuda — KUDA on Linux for the Radxa Dragon Q8B (Adreno 690 / Turnip Vulkan)

Measure-first port of the EwokOS **KUDA** (CUDA-driver-style library + GLSL kernels, upstream: <https://github.com/MisaZhu/ewokos>,
pinned commit `c409974`) to Linux on a Radxa Dragon Q8B (SC8280XP, 32 GB LPDDR4X, Mesa Turnip Vulkan), plus Turnip-specific tuning
for Qwen3-4B Q4_K_M decode/prefill. This repo holds **only my work**; the upstream tree and llama.cpp are fetched by `scripts/fetch-sources.sh`
(they are not vendored here). Models are not included.

Start with `RESULTS.md` (all measurements), `PROTOCOL.md` (pre-registered protocol), `LOG.md` (chronology) and `notes/q8b-handoff.md` (how to continue).

## Headline (Qwen3-4B-Instruct-2507 Q4_K_M, ctx 512, author's protocol, clocks pinned, 5 runs)
| | author (EwokOS native, 8gen3) | this port, untuned | this port, tuned |
|---|---|---|---|
| prefill, 20 tok | 1114 ms | 1365 ms | 559 ms |
| decode, 16 tok | 15.85 tok/s | 13.34 | 17.31 |
| decode, 96 tok | 15.59 tok/s | 13.18 | 17.20 |
Correctness: ~1e-5 max |dlogit| against the engine's own fp64 reference; greedy ids identical across tuning steps; 0 GPU hang events with the shipped image.

## Layout
- `port/backend_vk.c` — `struct kuda_backend` on Vulkan (buffer device address, push constants, one command buffer per step, `KUDA_VK_PROF=1` per-kernel GPU timing).
- `port/convert_shaders.py` — author's GLSL ES kernels -> Vulkan GLSL 450 -> KVK1 image. `port/gen_gemv_th.py` — GEMV generator with a thread-count parameter.
- `port/turnip-gemv.cfg`, `scripts/build-vk-ops-turnip.sh` — the tuned GEMV variants and image build.
- `port/native/*.comp` — hand-written native Vulkan kernels (split-K flash-decoding attention).
- `port/patches/` — small patches applied to **copies** of the upstream engine (NULL guards, batched prefill, kernel selection). Upstream is never modified.
- `port/test/`, `bench/` — teacher-forced logits tools, llama.cpp CPU reference, bandwidth micro-benchmarks.
- `scripts/` — build, pinning, measurement and soak scripts (they assume the checkout lives at `~/q8b-kuda`).
- `logs/` — raw logs behind every number in `RESULTS.md` (large logits dumps are omitted and regenerable).

## Licensing
Files derived from EwokOS (e.g. `port/gen_gemv_th.py`, `port/patches/*`, shader conversion inputs) follow the upstream license (Apache-2.0).
No license has been chosen yet for the rest of this repo; add a `LICENSE` file before reuse.
