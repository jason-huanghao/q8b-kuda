#!/usr/bin/env bash
# Prints the software stack the results depend on (kernel, Mesa/Turnip, FastRPC, DSP firmware, toolchain), to compare a board
# against logs/system-versions-2026-12-10.txt. Run: bash scripts/system-versions.sh | diff logs/system-versions-2026-12-10.txt -
. /etc/os-release
echo "os: $PRETTY_NAME"
echo "kernel: $(uname -r)"
echo "board: $(tr -d '\0' < /proc/device-tree/model 2>/dev/null)"
echo "ram_kB: $(awk '/MemTotal/{print $2}' /proc/meminfo)"
for p in linux-image-$(uname -r) mesa-vulkan-drivers libvulkan1 libdrm2 fastrpc libcdsprpc1 linux-firmware edk2-radxa-dragon-q8b \
         glslc glslang-tools gcc cmake ninja-build python3 qemu-user qemu-user-binfmt zstd; do
  dpkg-query -W -f='pkg: ${Package} ${Version}\n' "$p" 2>/dev/null || echo "pkg: $p (not installed)"
done
for f in /lib/firmware/qcom/sc8280xp/qccdsp8280.mbn; do [ -f "$f" ] && echo "firmware: $(sha256sum "$f" | cut -c1-16) $f"; done
echo "turnip heap limit: 3/4 of RAM unless LD_PRELOAD=build-llm-vk/heapshim.so (port/heapshim.c)"
