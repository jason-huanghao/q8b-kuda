# LOG — KUDA on Linux, Radxa Dragon Q8B

## 2026-12-06 Phase 0 (agent runs ON the board, not over SSH)
- Host: radxa-dragon-q8b, Ubuntu 26.04.1, kernel 7.0.11-10-qcom, aarch64, 8 cores, 30 GiB RAM, 15 GiB swap, NVMe 953G (949G free).
- Network: wlan0 (LAN address redacted) up; eth0/eth1 down. github.com reachable (HTTP/2 200).
- Because the agent runs locally, no SSH key/Mac scp step is needed; the Phase-0 exit test ("ssh board true") is replaced by "tools run locally".
- Mesa 26.2.7 kisak, libvulkan 1.4.341, radxa-firmware 0.2.44. Turnip device: "Turnip Adreno (TM) 690", Vulkan 1.3.354, driverID MESA_TURNIP; llvmpipe also present as GPU1.
- GPU devfreq 3d00000.gpu: governor simple_ondemand, 270..690 MHz (8 OPPs), governors: userspace, simple_ondemand (no "performance").
- CPU policy0 (A78C?, 0.3-2.44 GHz) and policy4 (X1C, 0.83-3.0 GHz), both governor=ondemand.
- Missing: g++, cmake, ninja, glslc, glslangValidator, spirv-val, clang, meson. dmesg + /sys/kernel/debug need root. sudo needs a password (user runs sudo).
- NOT on disk: qwen3-4b.gguf, any ewokos checkout.
- Note: apt-get -s showed that adding libdrm-dev would DOWNGRADE kisak's libdrm2; avoided.
