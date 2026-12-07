#!/usr/bin/env bash
# usage: memguard-run.sh [-f FLOOR_GIB] [-n NEED_GIB] -- CMD ARGS...
# Runs CMD as the preferred OOM victim (oom_score_adj 1000) and kills its process group if MemAvailable drops under FLOOR_GIB
# (default 1.5). Refuses to start (waiting up to 60 s for memory being freed by a previous GPU process) unless MemAvailable >= NEED_GIB.
# Written after the 2026-12-06 OOM crash (LOG.md): on this board GPU buffers do not count in RSS, so the kernel would kill the desktop.
set -uo pipefail
FLOOR=1.5; NEED=0
while [ $# -gt 0 ]; do case "$1" in -f) FLOOR=$2; shift 2;; -n) NEED=$2; shift 2;; --) shift; break;; *) break;; esac; done
avail() { awk '/MemAvailable/{printf "%.2f", $2/1048576}' /proc/meminfo; }
for i in $(seq 1 120); do awk -v a="$(avail)" -v n="$NEED" 'BEGIN{exit !(a>=n)}' && break; [ $i = 1 ] && echo "memguard: waiting for RAM ($(avail) < $NEED GiB)" >&2; sleep 0.5; done
awk -v a="$(avail)" -v n="$NEED" 'BEGIN{exit !(a>=n)}' || { echo "memguard: only $(avail) GiB available, need $NEED; not starting" >&2; exit 4; }
echo "memguard: start, MemAvailable $(avail) GiB, floor $FLOOR GiB" >&2
setsid choom -n 1000 -- "$@" <&0 & pid=$!   # <&0: a background command of a non-interactive shell would otherwise read /dev/null (q4e --serve reads stdin)
min=999
while kill -0 $pid 2>/dev/null; do
  a=$(avail); min=$(awk -v a="$a" -v m="$min" 'BEGIN{print (a<m)?a:m}')
  if awk -v a="$a" -v f="$FLOOR" 'BEGIN{exit !(a<f)}'; then echo "memguard: MemAvailable $a GiB < $FLOOR, killing $pid" >&2; kill -KILL -- -$pid 2>/dev/null; wait $pid; exit 3; fi
  sleep 0.2
done
wait $pid; rc=$?; echo "memguard: done rc=$rc, lowest MemAvailable $min GiB" >&2; exit $rc
