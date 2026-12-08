#!/usr/bin/env bash
# One-at-a-time use of the board between Claude sessions (GPU, NPU and RAM are shared; benchmarks need an idle board).
# usage: board-lock.sh status
#        board-lock.sh take OWNER MINUTES "what"     (fails, exit 1, if someone else holds it)
#        board-lock.sh release OWNER
# OWNER: gpu (decode / prefill optimisation session) or npu (Hexagon session).  The lock is the file run/BOARD_LOCK.
set -uo pipefail
L=$(cd "$(dirname "$0")/.." && pwd)/run/BOARD_LOCK; mkdir -p "$(dirname "$L")"
case "${1:-status}" in
  status) if [ -f "$L" ]; then cat "$L"; else echo free; fi ;;
  take) [ $# -ge 4 ] || { echo "usage: take OWNER MINUTES WHAT" >&2; exit 2; }
        line="owner=$2 since=$(date +%H:%M) until~=$(date -d "+$3 min" +%H:%M) what=$4"
        if (set -o noclobber; echo "$line" > "$L") 2>/dev/null; then echo "$line"
        elif grep -q "^owner=$2 " "$L"; then echo "$line" > "$L"; echo "$line"
        else echo "board is taken: $(cat "$L")" >&2; exit 1; fi ;;
  release) if [ -f "$L" ] && grep -q "^owner=${2:-?} " "$L"; then rm "$L"; echo released; else echo "not yours: $(cat "$L" 2>/dev/null || echo free)" >&2; exit 1; fi ;;
  *) echo "usage: board-lock.sh status|take|release" >&2; exit 2 ;;
esac
