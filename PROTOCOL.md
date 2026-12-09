# PROTOCOL — pre-registered before any official measurement (git commit time is the evidence)

Decided with the user (2026-12-06): the agent runs inside the GNOME session on the board, so GNOME cannot be stopped for the
main runs. Deviation from the brief's "isolate multi-user.target": **main runs = desktop idle** (no other GUI app active, screen
blank/idle-inhibit via `systemd-inhibit`, no animation); **one control run** of the llama.cpp-Vulkan tg row with the desktop
stopped (detached runner) quantifies the desktop's effect. The control result is reported next to the main one, whichever way it goes.

## Fixed inputs
- Model `~/q8b-kuda/models/qwen3-4b.gguf`, size 2,497,281,120 B, sha256 `3605803b982cb64aead44f6c1b2ae36e3acdb41d8e46c8a94c6533bc4c67e597` (verified before every session; mismatch = stop).
- llama.cpp commit 2ed8d0971bdc7b488dd58d21fd6ce1a0dc2b5737 (CPU: build-llama-cpu, GGML_VULKAN=OFF; Vulkan: build-llama-vk, GGML_VULKAN=ON), both -DGGML_NATIVE=ON Release.
- KUDA: scripts/build-llm-vk.sh output, ops.vkk from port/convert_shaders.py, EwokOS sources at c409974/3af01f1/10ad462 + patches P1-P3 (copies).
- Clocks: `sudo scripts/pin-clocks.sh pin` before the session (CPU performance, GPU min=max=690 MHz); `scripts/env-snapshot.sh` is logged before EVERY run
  (governors, current freqs, temperatures, load, GNOME state). A run whose snapshot shows a clock not at max, or GPU temp > 80 C, is discarded and repeated.
- Prompt for end-to-end runs: `bench/prompt.txt` (fixed text, ~512 tokens after tokenization is NOT assumed: pp/tg are taken from llama-bench; end-to-end uses the prompt below with `--temp 0`).
- Context: 2048. Threads (CPU): sweep {4,6,8}; the best-median setting is reported, all are listed.

## Metrics and repetitions
- llama-bench: `-p 512 -n 128 -r 1`, executed as **5 separate process runs per configuration** (cold-ish process each time), after 1 discarded warm-up run. Report mean ± sample stddev of t/s for pp512 and tg128.
- Cold vs warm: "cold" = first run after evicting the model's page cache (`dd iflag=nocache count=0`); "warm" = runs 2..6. Both reported.
- KUDA: `llm_vk --gen models/qwen3-4b.gguf --cubin ops_vkk.q8b --prompt <fixed> --tokens 128 --temp 0 --ignore-eos`, 5 runs after 1 warm-up; wall clock by external `/usr/bin/time -f %e` AND the program's own tok/s; both reported, they must agree within 5% or the discrepancy is explained.
- Roofline (decode): model bytes read per token (2.32 GiB = 2,497,281,120 B) / measured read bandwidth (Phase 1, large-size read_sum). tg tok/s as % of roofline.
- llama.cpp `test-backend-ops` (Vulkan vs CPU) run once; failures listed verbatim.

## Correctness criteria (stated in advance)
- Greedy (`--temp 0`) token ids: llama.cpp CPU is the reference. Pass = identical ids for >=128 tokens on >=3 prompts.
  Where fp16/fp32 reassociation makes ids drift: report first divergence index, top-1 agreement over 128 tokens, and max |logit diff| over the first 16 positions;
  accept as "numerically equivalent" only if top-1 agreement >= 99% AND max |logit diff| <= 0.05 (pre-registered threshold; typical logit scale ~10-30).
- Stability: no `gpu fault` / `hangcheck` / `msm` error lines in dmesg during a run; a run with one is a failed run, kept and reported.

## Decision gate (Phase 5), stated in advance
KUDA-Vulkan is "at least on par" with llama.cpp-Vulkan iff its warm tg128 mean is >= 0.95 x llama.cpp-Vulkan warm tg128 mean AND the difference is not
within noise in the wrong direction (mean - 2*sd_combined > 0.9 x). Otherwise -> report and ask the user: (a) tune shaders for Turnip, (b) msm-DRM path, (c) stop.

## Quality gate for the Qwen4-35B-A3B KUDA engine (pre-registered 2026-12-06, before any KLD measurement)
The user will use the engine as a daily agent, so no speed change may noticeably lower reply quality.
- Reference: llama.cpp CPU (pinned build, same GGUF), `llama-perplexity --kl-divergence-base` on a fixed agent-style corpus
  (moe/quality/: chat-formatted code / shell-agent / Chinese / counting prompts with llama.cpp greedy replies, plus bench/prompt*.txt), n_ctx 512.
- Measured by `q4e --kld BASEFILE` on BOTH engine paths: batched prefill (int8-activation GEMM) and decode (`--nobatch`, fp32-activation GEMV).
  Statistics are computed exactly as llama.cpp's --kl-divergence: mean KLD, same top-1 %, PPL ratio, RMS delta-p.
- Absolute gate (each path): mean KLD <= 0.005, same top-1 >= 98.0 %, PPL(ours)/PPL(llama.cpp) within [0.99, 1.01].
  If the current committed engine fails it, that is reported to the user before any further speed work (llama.cpp itself quantizes activations, so part of a difference can be on its side; the fp64 per-kernel references decide which).
- Relative gate for every optimization commit: mean KLD <= 1.10 x baseline + 0.0005 and same top-1 >= baseline - 0.5 pt on both paths; otherwise the change is not committed.
- Speculative decoding (MTP) must be lossless w.r.t. the engine's own greedy output: only drafts equal to the verifier's argmax are accepted; checked by comparing generated ids with and without MTP (the verifier runs the batched path, so its numerics are gated by the batched-path numbers above).

### Amendment 2026-12-07 (approved by the user; written AFTER seeing RESULTS.md step 18, so not pre-registered)
Replaces the absolute gate above. The llama.cpp-based limits were tighter than llama.cpp's own distance from near-exact arithmetic (step 17).
- Reference: the exact F16 logits (logs/moe/quality/kld-exact-512.bin), same corpus and positions.
- Absolute gate (each path): mean KLD <= 0.0183 and same top-1 >= 95.16 % (llama.cpp CPU Q4 against that reference). The PPL-ratio limit is dropped; PPL is still reported.
- Relative gate per optimization commit: unchanged formula, baseline = step 18 (decode 0.0073 / 98.04 %, prefill 0.0180 / 95.29 %). Both gates apply.
- MTP: the verifier keeps the decode path's fp32 activations; generated ids with MTP must equal the decode-path greedy ids (replaces "the verifier runs the batched path").

### Exception 2026-12-09: NPU prefill (step N2) accepted by the user despite the absolute prefill gate (written after the measurement)
- Measured (RESULTS.md "NPU step N2: paired full-model check"): batched prefill with the NPU 0.021471 / 95.163 % vs GPU-only 0.016750 / 95.817 % on the
  765 gate positions -> fails the absolute KLD limit 0.0183 and the relative gate. Paired per-position comparison in one process: median difference 0,
  sign test even (377 / 388), 89 % of the mean gap from 10 positions (half from one flipped position, KLD 1.805 vs 0.0002); 4k: difference inside the
  bootstrap interval. Every NPU matmul is more accurate than the GPU int8 path (fp64 check, all 40 layers).
- The user decided ("改为默认开启", 2026-12-09) to make the NPU path the default for its +13 % prefill. Decode is not affected (decode KLD 0.0080 unchanged).
- Lesson for future gates: with 765 heavy-tailed positions one flipped position moves the mean by up to 0.0024; report the paired median / sign test and
  bootstrap interval next to the mean (Q4E_KLD_PAIR) before calling a change a regression. Q4E_NPU=0 gives the gate-passing GPU-only path.

