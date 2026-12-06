#!/usr/bin/env bash
# Build EwokOS's host shader compiler (vendored Mesa NIR+ir3) and generate ops.q8b with the author's toolchain.
# Output goes to ~/q8b-kuda/build-ewok-gen (reference tree is not modified except make's -MMD .d files in OUT).
set -uo pipefail
cd ~/q8b-kuda/src/ewokos/hardwares/qcom/8gen3/system/libs/kuda
OUT=~/q8b-kuda/build-ewok-gen; mkdir -p $OUT
make -j6 -f tools/Makefile.host OUT=$OUT HOST_CC=gcc HOST_CXX=g++ image
