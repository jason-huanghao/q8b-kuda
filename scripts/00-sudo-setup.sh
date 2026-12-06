#!/usr/bin/env bash
# Run as:  sudo bash ~/q8b-kuda/scripts/00-sudo-setup.sh
# Installs the build/test toolchain and lets the radxa user read the kernel log.
# Does NOT touch mesa/libdrm (verified with apt-get -s: only openssl/nghttp2/libevent/libc-dev get bumped).
set -euo pipefail
apt-get update
apt-get install -y build-essential cmake ninja-build pkg-config git \
    glslc glslang-tools spirv-tools libvulkan-dev vulkan-validationlayers \
    libcurl4-openssl-dev
# allow non-root dmesg until next reboot (needed for GPU fault checks)
sysctl kernel.dmesg_restrict=0
echo "OK: toolchain installed, dmesg readable."
