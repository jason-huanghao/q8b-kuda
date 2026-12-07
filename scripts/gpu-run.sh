#!/usr/bin/env bash
# usage: gpu-run.sh [-n NEED_GIB] [-f FLOOR_GIB] [-l LEAK_MAX_GIB] -- CMD ARGS...
# Wrapper for EVERY GPU program on this board (q4e, synthetic kernel tests, llama.cpp).
# 1. Refuses to start when GPU memory the driver failed to free ("Unevictable" in /proc/meminfo, ~0.65 GiB after boot) is already
#    above LEAK_MAX (default 2.5 GiB): only a reboot frees it, and the board crashed on 2026-12-07 08:09 with 5.7 GiB of it held
#    (cause not proven; no kernel log readable without the adm group).
# 2. Runs CMD under memguard-run.sh (preferred OOM victim, killed if MemAvailable < FLOOR; NEED checked before start).
# 3. Afterwards appends the Unevictable growth of this run to logs/moe/gpu-leak.log, to find which runs leak.
set -uo pipefail
NEED=2; FLOOR=2.0; LEAKMAX=2.5
while [ $# -gt 0 ]; do case "$1" in -n) NEED=$2; shift 2;; -f) FLOOR=$2; shift 2;; -l) LEAKMAX=$2; shift 2;; --) shift; break;; *) break;; esac; done
D=$(cd "$(dirname "$0")/.." && pwd)
unev() { awk '/^Unevictable/{printf "%.2f", $2/1048576}' /proc/meminfo; }
u0=$(unev)
if awk -v u="$u0" -v m="$LEAKMAX" 'BEGIN{exit !(u>m)}'; then
  echo "gpu-run: Unevictable $u0 GiB > $LEAKMAX GiB (leaked GPU memory); not starting - reboot first" >&2; exit 5; fi
bash "$D/scripts/memguard-run.sh" -n "$NEED" -f "$FLOOR" -- "$@"; rc=$?
sleep 2; u1=$(unev)
printf '%s rc=%d unevictable %s -> %s GiB (+%s) : %s\n' "$(date -u +%FT%TZ)" "$rc" "$u0" "$u1" "$(awk -v a="$u0" -v b="$u1" 'BEGIN{printf "%.2f", b-a}')" "$(echo "$(basename "$1") ${*:2:12}" | cut -c1-300)" >> "$D/logs/moe/gpu-leak.log"
echo "gpu-run: rc=$rc, Unevictable $u0 -> $u1 GiB" >&2
exit $rc
