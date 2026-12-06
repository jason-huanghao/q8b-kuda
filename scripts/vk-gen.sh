#!/usr/bin/env bash
# usage: vk-gen.sh LABEL "q4k3 W R ksplit" ["q4k W R ksplit" ...]   regenerate GEMV shaders with the author's gen_gemv.py, then profile (vk-ab.sh)
set -euo pipefail; cd ~/q8b-kuda
L=$1; shift
S=src/ewokos/hardwares/qcom/8gen3/system/libs/kuda; V=build-variants/src-$L; rm -rf $V; mkdir -p build-variants; cp -r $S/shaders $V
for spec in "$@"; do
  set -- $spec
  case $1 in q4k3) f=q4k_gemv3;; q4k) f=q4k_gemv;; q6k) f=q6k_gemv;; q6k3) f=q6k_gemv3;; *) echo "bad kind $1"; exit 2;; esac
  GEMV_TH=${5:-64} python3 -I port/gen_gemv_th.py $1 $2 $3 $V/$f.comp ${4:-1}
done
SHADER_SRC=$V bash scripts/vk-ab.sh $L "" 
