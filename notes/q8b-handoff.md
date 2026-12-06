# q8b handoff (board-local copy; the Mac path in the brief is not reachable from the board)
Repo: ~/q8b-kuda (git). Read RESULTS.md first, LOG.md for chronology.
Done: P0 env; P3 compiler comparison (Turnip not worse); shader conversion 38/38 -> ops.vkk; ewok host compiler builds on Linux.
Pending user actions: (1) sudo apt install spirv-headers (llama.cpp Vulkan build); (2) copy qwen3-4b.gguf to ~/q8b-kuda/models/;
 (3) sudo bash ~/q8b-kuda/scripts/pin-clocks.sh pin before any official measurement; (4) decide GNOME-off protocol (see LOG).
Next: backend_vk.c, CPU-sim selftest baseline, llama.cpp Vulkan build + baselines.

## 2026-12-06 status (optimization round 1 done)
- Tuned image: `scripts/build-vk-ops-turnip.sh` -> build-vk-turnip/ops_vkk.q8b (configs in port/turnip-gemv.cfg). Engine patches P1-P4b via port/patches/make_engine_patch.py. Backend profiling: KUDA_VK_PROF=1. A/B loop: scripts/vk-gen.sh LABEL "kind W R ksplit".
- Author-protocol numbers now: prefill 562 ms (author 1114), decode 16.7/16.5 tok/s (author 15.85/15.59), llama.cpp CPU 11.3, llama.cpp Vulkan produces garbage (K-quant MUL_MAT wrong on Turnip).
- Open: Q4_K down (K=9728) 30 GB/s outlier; attention at long ctx; quantized-activation (dp4a-style) path not tried; msm-DRM path not tried.
