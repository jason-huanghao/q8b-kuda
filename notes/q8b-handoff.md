# q8b handoff (board-local copy; the Mac path in the brief is not reachable from the board)
Repo: ~/q8b-kuda (git). Read RESULTS.md first, LOG.md for chronology.
Done: P0 env; P3 compiler comparison (Turnip not worse); shader conversion 38/38 -> ops.vkk; ewok host compiler builds on Linux.
Pending user actions: (1) sudo apt install spirv-headers (llama.cpp Vulkan build); (2) copy qwen3-4b.gguf to ~/q8b-kuda/models/;
 (3) sudo bash ~/q8b-kuda/scripts/pin-clocks.sh pin before any official measurement; (4) decide GNOME-off protocol (see LOG).
Next: backend_vk.c, CPU-sim selftest baseline, llama.cpp Vulkan build + baselines.
