#!/usr/bin/env bash
# Downloads the reference data behind the quality numbers in RESULTS.md and unpacks it where the test scripts read it.
# Source: GitHub release "reference-data-2026-12-10" of this repository (6 zstd files, 101 MB; 2.8 GB unpacked).
#   logs/moe/quality/kld-base.bin            llama.cpp CPU Q4 logits on moe/quality/corpus.txt (step 16, the original gate)
#   logs/moe/quality/kld-exact-512.bin       exact-arithmetic logits: the same Q4 weights expanded to F16 (step 17; making it
#                                            needs a 107 GB temporary file and hours of CPU time)
#   logs/moe/quality/long/q4-sparse-4096.bin long-context reference, 4096-token windows (step 33)
#   logs/correct/tfattn-prompt{,2,3}.lg      Qwen3-4B teacher-forced logits from llama.cpp CPU (phase 4.4 correctness check)
# Files already present with the right SHA-256 are left alone.
set -euo pipefail
D=$(cd "$(dirname "$0")/.." && pwd); cd "$D"
REPO=jason-huanghao/q8b-kuda; TAG=reference-data-2026-12-10; B=https://github.com/$REPO/releases/download/$TAG
TMP=$(mktemp -d); trap 'rm -rf "$TMP"' EXIT
while read -r zsha sha path; do
  if [ -f "$path" ] && echo "$sha  $path" | sha256sum -c --status -; then echo "$path: present, SHA-256 OK"; continue; fi
  z="$TMP/$(basename "$path").zst"
  # anonymous download works once the repository is public; while it is private, gh (logged in with access) fetches the asset
  curl -L --fail --retry 5 -s -o "$z" "$B/$(basename "$path").zst" ||
    gh release download "$TAG" --repo "$REPO" --pattern "$(basename "$path").zst" --output "$z" --clobber
  echo "$zsha  $z" | sha256sum -c --status - || { echo "$(basename "$z"): SHA-256 mismatch"; exit 1; }
  mkdir -p "$(dirname "$path")"; zstd -q -d -f "$z" -o "$path"
  echo "$sha  $path" | sha256sum -c -
done <<'EOF'
a8c8c4e99b1d14fd063918cc16c0d7b0732feef9abb879edc5e3c5297a23d58d 1912cb997fcce3347ca53357a4a7a4730f1af4fbf125c36802bc2aa3490c8b48 logs/moe/quality/kld-base.bin
f51275d6847ca2dceb9945c3bb5a2c5423895f218be4dff740f02148c594d1b6 af93762ae12ceb415932b9bb2c920b586be131b2b0f73e2fdddac21295b27642 logs/moe/quality/kld-exact-512.bin
a5fd76b59d693b6eacdc5dd5605dc0905c59b82379447b1f85769739e7eb9351 e5cc19673706f840b71ba571d5bd8977b13801f674dee4a4642628d66c12d343 logs/moe/quality/long/q4-sparse-4096.bin
0dcf5c22589a449368e95ff33dd3867e3a797cb1c591e83fd373bf95ed9f4368 e1cc148ab6917cab923bde6e246b2a32dcdb72817410c083699ef7e3c832e4a7 logs/correct/tfattn-prompt.lg
40dd1c51b6ea4262efc423e4570258f8e66a219307b2a65cfeb69da6173edea8 5033558e22bf3d0250d9690def59b417f155ed7b1431e5f7a680ffb56355bc1e logs/correct/tfattn-prompt2.lg
7e333818fbcb5864a13d488e798ad969cd6b6b9de91bb9c068d4c83001ae773b 68a9757bda979e1ce8641a7a91222351488b110aadf85490984a42f4b6766fa4 logs/correct/tfattn-prompt3.lg
EOF
