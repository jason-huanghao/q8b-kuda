# Reproducing the results

Everything a result depends on is either in this repository or fetched by a script at a pinned version and checked by SHA-256.
Nothing third-party is vendored: the models and the Hexagon SDK have their own licences, and EwokOS / llama.cpp are fetched at fixed commits.

| what | where it comes from | pinned by |
|---|---|---|
| engine, kernels, NPU library, server, tests, logs | this repository | git commit |
| EwokOS (KUDA library, author's shaders) | github.com/MisaZhu/ewokos `c409974ad0f7` (+ submodules) | `scripts/fetch-sources.sh` |
| llama.cpp (CPU reference, KLD references, perplexity tool) | github.com/ggml-org/llama.cpp `2ed8d0971bdc` (b13024) | `notes/llama.cpp.pin` |
| HVX/HMX helpers for the DSP library | github.com/strongtz/llama.cpp `d57f1909688a` (branch sc8280xp-v68) + `logs/npu/llama.cpp-npu-q8b.patch` | `fetch-sources.sh --npu` |
| Hexagon SDK 6.7.0.0, x86-64 Linux build (742 MB, Qualcomm licence) | github.com/snapdragon-toolchain/hexagon-sdk release v6.7.0.0 | SHA-256 in `fetch-sources.sh` |
| x86-64 sysroot for hexagon-clang under qemu-user (5 .deb, 2.5 MB) | archive.ubuntu.com, Ubuntu 26.04 amd64 | SHA-256 in `fetch-sources.sh` |
| Qwen4-35B-A3B Q4_K_M GGUF (38,576,714,016 B) | huggingface.co/AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF @ `ba0c5c9d` | SHA-256 in `scripts/fetch-models.sh` |
| Qwen3-4B-Instruct-2507 Q4_K_M GGUF (2,497,281,120 B) | huggingface.co/unsloth/Qwen3-4B-Instruct-2507-GGUF @ `a06e946b` | SHA-256 in `scripts/fetch-models.sh` |
| quality references (KLD logits, 2.8 GB unpacked, 101 MB as zstd) | GitHub release `reference-data-2026-12-10` of this repository | SHA-256 in `scripts/fetch-refdata.sh` |
| OS, kernel, Mesa/Turnip, FastRPC, DSP firmware | Radxa's Ubuntu 26.04 image + kisak Mesa PPA | `logs/system-versions-2026-12-10.txt` |

`bash scripts/fetch-models.sh --check` asks Hugging Face, without downloading, whether both model files are still served with the same size
and SHA-256 (checked OK on 2026-12-10). The Qwen4 repository has since been reorganised (split files, a re-quantised build that differs in 18
tensors); only the pinned revision gives the file used here.

## Hardware and system
Radxa Dragon Q8B, 32 GB RAM (SC8280XP: Adreno 690, Hexagon V68 CDSP). Compare your board with the recorded stack:
```bash
bash scripts/system-versions.sh | diff logs/system-versions-2026-12-10.txt -
```
Key versions: Ubuntu 26.04.1, kernel 7.0.11-10-qcom, Mesa 26.2.7 (kisak PPA, Turnip), libvulkan 1.4.341, fastrpc 1.0.9, glslc 2026.1, gcc 15.2.
Another Mesa or kernel may run fine but is not what the numbers were measured on. The toolchain packages are in `scripts/00-sudo-setup.sh`
(run it with sudo yourself; it does not touch Mesa).

## Steps
Paths assume the checkout at `~/q8b-kuda`.
```bash
bash scripts/fetch-sources.sh --npu      # sources at pinned commits; SDK + sysroot (omit --npu for the GPU-only engine)
bash scripts/fetch-models.sh             # 41 GB from Hugging Face, resumable, SHA-256 checked
bash scripts/fetch-refdata.sh            # only for the quality (KLD) tests
bash scripts/build-llama.sh              # llama.cpp CPU reference (build-llama-cpu)
bash scripts/build-vk-ops-turnip.sh      # GPU kernel image build-vk-turnip/ops_vkk.q8b
bash scripts/build-npu.sh                # DSP library (hexagon-clang under qemu-user)
bash scripts/build-q4e.sh                # build-llm-vk/q4e
gcc -O2 -shared -fPIC -o build-llm-vk/heapshim.so port/heapshim.c -ldl
```

## Checks, and what to compare against
Speed numbers need pinned clocks (`sudo bash scripts/pin-clocks.sh pin`, see PROTOCOL.md); the README's Qwen4 table was measured without.
GPU programs go through `scripts/gpu-run.sh` (memory guard). Turnip leaks GPU memory: run one full-model test per boot.

| result (README / RESULTS.md) | command | compare with |
|---|---|---|
| Qwen4 speed, MTP, KLD vs exact and vs llama.cpp Q4 at 4096 (step 38) | `bash scripts/test-full-s38.sh` (~30 min) | `logs/moe/quality/q4e-vs-exact-s38.log`; generated ids: `diff` line in the script header |
| GPU-only engine | same with `Q4E_NPU=0` | `logs/moe/quality/q4e-vs-exact-n2.log` |
| llama.cpp CPU baseline (5.9 tok/s) | `build-llama-cpu/bin/llama-cli`, see LOG.md 2026-12-06 | `logs/moe/cpu-ref-smoke.*` |
| Qwen3-4B KUDA headline (17.3 tok/s) | `bash scripts/phase5-kuda-speed.sh` | `logs/phase5/` |
| chat server | `bash scripts/serve.sh` | `docs/agents.md` (tested results) |

Greedy decoding is deterministic on this stack: the generated token ids should match the logged runs exactly; KLD values match to the printed
precision. Timings vary by a few per cent with temperature and background load (`scripts/env-snapshot.sh` is logged before each run).

## Regenerating the reference data instead of downloading it
- `kld-base.bin`: `llama-perplexity --kl-divergence-base` on `moe/quality/corpus.txt` with the pinned llama.cpp CPU build (RESULTS.md step 16).
- `kld-exact-512.bin`: the same Q4 weights expanded to F16 (107 GB temporary file), then the same command (step 17); hours of CPU time.
- `long/q4-sparse-4096.bin`: `bash scripts/kld-long-ref.sh` (step 33).
- `logs/correct/tfattn-prompt*.lg`: teacher-forced Qwen3-4B logits from llama.cpp CPU (LOG.md, phase 4.4).
