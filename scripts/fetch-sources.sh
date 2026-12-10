#!/usr/bin/env bash
# Fetches the third-party sources into src/ at the exact commits used for every result in RESULTS.md (nothing is vendored).
#   bash scripts/fetch-sources.sh          # EwokOS (KUDA) and llama.cpp (CPU reference, quality tools)
#   bash scripts/fetch-sources.sh --npu    # also the NPU build inputs: strongtz/llama.cpp sc8280xp-v68 + our patch,
#                                          # Hexagon SDK 6.7.0.0 (x86-64 Linux build, 742 MB) and the x86-64 sysroot its tools need
#                                          # under qemu-user (5 Ubuntu 26.04 amd64 packages, 2.5 MB)
# Downloads are checked against the SHA-256 values below; a mismatch stops the script.
set -euo pipefail
D=$(cd "$(dirname "$0")/.." && pwd); mkdir -p "$D/src"; cd "$D/src"

pin() {  # pin DIR URL COMMIT: clone once, then check out exactly COMMIT
  [ -d "$1/.git" ] || git clone --no-checkout "$2" "$1"
  git -C "$1" cat-file -e "$3^{commit}" 2>/dev/null || git -C "$1" fetch -q origin "$3"
  git -C "$1" checkout -q "$3"; echo "$1: $(git -C "$1" rev-parse HEAD)"
}
get() {  # get URL FILE SHA256: download (resumable) unless FILE already has SHA256
  if [ -f "$2" ] && echo "$3  $2" | sha256sum -c --status -; then return; fi
  curl -L --fail -C - --retry 5 -o "$2" "$1"
  echo "$3  $2" | sha256sum -c -
}

pin ewokos https://github.com/MisaZhu/ewokos.git c409974ad0f797f563727c4ae11ac80f8c87f9e7
git -C ewokos submodule update --init; git -C ewokos submodule status
pin llama.cpp https://github.com/ggml-org/llama.cpp.git "$(cat "$D/notes/llama.cpp.pin")"
[ "${1:-}" = --npu ] || exit 0

# strongtz/llama.cpp, branch sc8280xp-v68 (MIT): source of the HVX/HMX helpers compiled into our DSP library
pin llama.cpp-npu https://github.com/strongtz/llama.cpp.git d57f1909688a129abd2c5ef46d663ba5546f6509
P="$D/logs/npu/llama.cpp-npu-q8b.patch"
if git -C llama.cpp-npu apply --reverse --check "$P" 2>/dev/null; then echo "llama.cpp-npu: patch already applied"
else git -C llama.cpp-npu apply "$P"; echo "llama.cpp-npu: applied $(basename "$P")"; fi

# Hexagon SDK 6.7.0.0 (Qualcomm licence; downloaded, never redistributed here)
mkdir -p dl
SDK=hexagon-sdk-v6.7.0.0-amd64-lnx.tar.xz
if [ ! -d hexagon-sdk/6.7.0.0 ]; then
  get "https://github.com/snapdragon-toolchain/hexagon-sdk/releases/download/v6.7.0.0/$SDK" "dl/$SDK" \
      00725fc449916d7b9af2c2a3c6b54d61f3c872d5dbc1d3ca3fd2f839b1d5dc70
  mkdir -p hexagon-sdk && tar -C hexagon-sdk -xJf "dl/$SDK"
  [ -d hexagon-sdk/6.7.0.0 ] || { echo "unexpected archive layout: scripts/build-npu.sh expects src/hexagon-sdk/6.7.0.0 (see: ls src/hexagon-sdk)"; exit 1; }
fi

# x86-64 sysroot for hexagon-clang / qaic under qemu-user (QEMU_LD_PREFIX in scripts/build-npu.sh)
mkdir -p x86-sysroot/debs
U=http://archive.ubuntu.com/ubuntu/pool/main
while read -r sha path; do
  f="x86-sysroot/debs/$(basename "$path")"; get "$U/$path" "$f" "$sha"; dpkg-deb -x "$f" x86-sysroot
done <<'EOF'
1e4e2e2194a5fb6261d733097117a9df7437211d14bbe05c573c1047ce2b549e g/glibc/libc6_2.43-2ubuntu2.8_amd64.deb
2fb4d81c14fdf34251639ae82f5181f9f98480ea16125d535571ac1be9db3065 g/gcc-16/libgcc-s1_16-20260322-1ubuntu1_amd64.deb
82fa61135e7154d7958feaa91ec1808a688eb1e0e06822ab35e99e2480feb148 g/gcc-16/libatomic1_16-20260322-1ubuntu1_amd64.deb
a9bbe9d4a4bcd5875bbd0f53e67c379bc881d1c1a80522d51dfb4b107cc31819 g/gmp/libgmp10_6.3.0+dfsg-5ubuntu2_amd64.deb
10084666f747247550c3e82f9a12cbfd9184c19241a42eb34d8893ecb8e03b35 z/zlib/zlib1g_1.3.dfsg+really1.3.1-1ubuntu3.2_amd64.deb
EOF
echo "x86-sysroot: ready"
