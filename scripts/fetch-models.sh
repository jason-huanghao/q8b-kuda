#!/usr/bin/env bash
# Downloads the model files behind RESULTS.md into models/, each pinned to a Hugging Face revision and checked by SHA-256.
#   bash scripts/fetch-models.sh           # Qwen4-35B-A3B (38.58 GB) and Qwen3-4B (2.50 GB); files already present are verified
#   bash scripts/fetch-models.sh --check   # no download: check that every pinned file is still served with the same size and SHA-256
# A resumed download once left a 215 MiB zero hole (LOG.md, 2026-12-06): the SHA-256 check catches that; delete the .part file and rerun.
set -euo pipefail
D=$(cd "$(dirname "$0")/.." && pwd); mkdir -p "$D/models"; cd "$D/models"
CHECK=0; [ "${1:-}" = --check ] && CHECK=1
rc=0
while read -r name repo rev file size sha; do
  url="https://huggingface.co/$repo/resolve/$rev/$file"
  if [ $CHECK = 1 ]; then
    h=$(curl -s -I --max-time 30 "$url")
    s=$(echo "$h" | awk -F': ' 'tolower($1)=="x-linked-size"{print $2}' | tr -d '\r')
    e=$(echo "$h" | awk -F': ' 'tolower($1)=="x-linked-etag"{print $2}' | tr -d '\r"')
    b=$(curl -s -L -r 0-3 -o /dev/null -w '%{http_code}' --max-time 60 "$url")
    if [ "$s" = "$size" ] && [ "$e" = "$sha" ] && [ "$b" = 206 ]; then echo "OK      $name ($repo@${rev:0:8})"
    else echo "CHANGED $name: size '$s' sha256 '$e' first bytes HTTP $b"; rc=1; fi
    continue
  fi
  if [ -f "$name" ] && [ "$(stat -c %s "$name")" = "$size" ] && echo "$sha  $name" | sha256sum -c --status -; then
    echo "$name: present, SHA-256 OK"; continue; fi
  echo "$name: downloading $size B from $repo@$rev"
  curl -L --fail -C - --retry 20 --retry-delay 10 --retry-all-errors -o "$name.part" "$url"
  [ "$(stat -c %s "$name.part")" = "$size" ] || { echo "$name.part: wrong size"; exit 1; }
  echo "$sha  $name.part" | sha256sum -c - && mv "$name.part" "$name"
done <<'EOF'
Qwen4-35B-A3B-Uncensored-AD-Q4_K_M.gguf AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF ba0c5c9d155d34392e68273e50d182deee651f1d Qwen4-35B-A3B-Uncensored-AD-Q4_K_M.gguf 38576714016 3081f7e216cc65e1d07073a7df90917a175cc1d36a00b6f2aac5676d2d3ec683
qwen3-4b.gguf unsloth/Qwen3-4B-Instruct-2507-GGUF a06e946bb6b655725eafa393f4a9745d460374c9 Qwen3-4B-Instruct-2507-Q4_K_M.gguf 2497281120 3605803b982cb64aead44f6c1b2ae36e3acdb41d8e46c8a94c6533bc4c67e597
EOF
exit $rc
