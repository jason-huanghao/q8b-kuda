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

## Phase 4 — port (in progress)
- port/convert_shaders.py: 38/38 kernels -> Vulkan GLSL 450 (buffer_reference + push constants), glslc OK, spirv-val OK -> ops.vkk.
- EwokOS host compiler builds and runs on Linux/aarch64 (gcc 15): ops.q8b = 38 kernels, 198620 bytes.

## Discrepancies found in the brief's premises (not mine to hide)
- "744 pass / 16 known failures" selftest baseline: the author's own docs also say 296/16 (q8b-rebuild-llm-report-20261201.md:19) — different selftest revisions. Will measure, not assume.
- upstream projects/llm/scripts/run_sim_selftest.sh does not build at the pinned commit (globs orin sources the core Makefile deliberately excludes).
