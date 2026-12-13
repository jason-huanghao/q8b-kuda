#!/usr/bin/env bash
# Start the chat server (web page + OpenAI-compatible API) for Qwen4-35B-A3B on this board.
#   bash scripts/serve.sh          # this machine only: http://127.0.0.1:8080
#   bash scripts/serve.sh --lan    # the whole LAN, with an API key (kept in ~/.config/q4server/api-key, mode 600; created on first use)
# Env: PORT (8080), CTX (context tokens, default 16384, the tested size; up to 32768), EFFORT (default reasoning effort: high), HEAP (GPU heap GiB, 24),
#      MODEL (first model: q4_k_m | iq3_s | iq2_xs, default q4_k_m), LORA (pi = merge the Pi LoRA adapter; default none); extra args go to q4server.py.
# The page's model button switches between the models (and the LoRA) while the server runs: each switch restarts the engine (~1 min).
# The server holds ~22 GiB of GPU memory while it runs; it takes the board lock (scripts/board-lock.sh) for as long as it is up.
set -euo pipefail; cd "$(dirname "$0")/.."
LAN=0; [ "${1:-}" = --lan ] && { LAN=1; shift; }
PORT=${PORT:-8080}; CTX=${CTX:-16384}; EFFORT=${EFFORT:-high}; HEAP=${HEAP:-24}
ARGS=(--port "$PORT" --ctx "$CTX" --effort "$EFFORT" --gpu-heap-gb "$HEAP" --model "${MODEL:-q4_k_m}")
[ -n "${LORA:-}" ] && ARGS+=(--lora "$LORA")
if [ $LAN = 1 ]; then
  KEYF=~/.config/q4server/api-key
  if [ ! -s "$KEYF" ]; then
    mkdir -p "$(dirname "$KEYF")"; chmod 700 "$(dirname "$KEYF")"
    (umask 077; head -c 24 /dev/urandom | base64 | tr -d '/+=\n' > "$KEYF")
    echo "created a new API key in $KEYF"
  fi
  export Q4_API_KEY; Q4_API_KEY=$(cat "$KEYF")
  IP=$(hostname -I 2>/dev/null | awk '{print $1}')
  ARGS+=(--host 0.0.0.0)
  echo "LAN mode: web chat http://${IP:-<board-ip>}:$PORT   API base URL http://${IP:-<board-ip>}:$PORT/v1"
  echo "API key: cat $KEYF   (paste it into the page's Settings and into your agent's config / Q4_API_KEY)"
else
  echo "local mode: http://127.0.0.1:$PORT   (bash scripts/serve.sh --lan for other machines)"
fi
bash scripts/board-lock.sh take gpu 1440 "chat server (scripts/serve.sh)"
trap 'bash scripts/board-lock.sh release gpu >/dev/null 2>&1 || true' EXIT
python3 moe/server/q4server.py "${ARGS[@]}" "$@"
