#!/bin/bash
# Fetch the IQ3_S and IQ2_XS split GGUFs of Qwen4-35B-A3B-Uncensored (AtomicChat). Shard 2 is shared (same sha256).
set -u
D=${D:-$HOME/q8b-kuda/models/qwen4-iq}
B=https://huggingface.co/AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF/resolve/main
mkdir -p "$D"; cd "$D" || exit 1
fetch() { # name size sha256
  local f=$1 n=$2 h=$3
  if [ -f "$f.ok" ]; then echo "$f already verified"; return 0; fi
  for try in 1 2 3 4 5 6 7 8; do
    curl -fL --retry 5 --retry-delay 10 -C - -o "$f" "$B/$f" && break
    echo "curl rc=$? try $try for $f"; sleep 20
  done
  local s; s=$(stat -c %s "$f")
  [ "$s" = "$n" ] || { echo "SIZE MISMATCH $f $s != $n"; return 1; }
  sync -f "$f"
  local got; got=$(sha256sum "$f" | cut -d' ' -f1)
  if [ "$got" = "$h" ]; then echo "$got" > "$f.ok"; echo "OK $f $got"; else echo "SHA MISMATCH $f $got != $h"; return 1; fi
}
fetch Qwen4-35B-A3B-Uncensored-AD-IQ2_XS-00001-of-00002.gguf 12709689632 ea8aebb0039f5473b6c36191a45b71465df6c14935201aea24a77a38cac508ba
fetch Qwen4-35B-A3B-Uncensored-AD-IQ3_S-00002-of-00002.gguf 11520258240 49b857ad091ade192fedea77effbb613853803ec78cfef2a021d0502106ad089
ln -f Qwen4-35B-A3B-Uncensored-AD-IQ3_S-00002-of-00002.gguf Qwen4-35B-A3B-Uncensored-AD-IQ2_XS-00002-of-00002.gguf
cp Qwen4-35B-A3B-Uncensored-AD-IQ3_S-00002-of-00002.gguf.ok Qwen4-35B-A3B-Uncensored-AD-IQ2_XS-00002-of-00002.gguf.ok   # same file: the server offers a model only when every shard has its stamp
fetch Qwen4-35B-A3B-Uncensored-AD-IQ3_S-00001-of-00002.gguf 19568091424 62aff77b4b3e26b23c6e1e50c3e9eb6f185585a4b9d5f2361789377de966d0dc
echo ALL_DONE
