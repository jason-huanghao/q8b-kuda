#!/usr/bin/env bash
# Run as:  sudo bash ~/q8b-kuda/scripts/pin-clocks.sh [pin|unpin]
# pin: CPU governor=performance, GPU devfreq pinned at max (690 MHz). Logs result.
set -euo pipefail
G=/sys/class/devfreq/3d00000.gpu
case "${1:-pin}" in
pin)
  for p in /sys/devices/system/cpu/cpufreq/policy*; do echo performance > $p/scaling_governor; done
  echo performance > $G/governor 2>/dev/null || { echo userspace > $G/governor; echo $(cat $G/max_freq) > $G/userspace/set_freq 2>/dev/null || true; }
  echo $(cat $G/max_freq) > $G/min_freq
  ;;
unpin)
  for p in /sys/devices/system/cpu/cpufreq/policy*; do echo ondemand > $p/scaling_governor; done
  echo 270000000 > $G/min_freq; echo simple_ondemand > $G/governor
  ;;
esac
for p in /sys/devices/system/cpu/cpufreq/policy*; do echo "$p gov=$(cat $p/scaling_governor) cur=$(cat $p/scaling_cur_freq)"; done
echo "gpu gov=$(cat $G/governor) cur=$(cat $G/cur_freq) min=$(cat $G/min_freq) max=$(cat $G/max_freq)"
