#!/usr/bin/env bash
# One-line-per-fact environment snapshot, logged before every measured run.
G=/sys/class/devfreq/3d00000.gpu
echo "snapshot $(date -Is) uptime=$(cut -d' ' -f1 /proc/uptime) load=$(cut -d' ' -f1-3 /proc/loadavg)"
for p in /sys/devices/system/cpu/cpufreq/policy*; do echo "cpu $(basename $p) gov=$(cat $p/scaling_governor) cur=$(cat $p/scaling_cur_freq) max=$(cat $p/cpuinfo_max_freq)"; done
echo "gpu gov=$(cat $G/governor) cur=$(cat $G/cur_freq) min=$(cat $G/min_freq) max=$(cat $G/max_freq)"
t=""; for z in /sys/class/thermal/thermal_zone*; do n=$(cat $z/type); case $n in gpuss-0*|gpuss-4*|cpu0-0*|cpu4-0*|cluster0*|cluster1*|mem-0*) t="$t $n=$(( $(cat $z/temp)/1000 ))C";; esac; done; echo "temps$t"
echo "mem_avail_MB=$(awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo) swap_used_MB=$(awk '/SwapTotal/{t=$2}/SwapFree/{f=$2}END{print int((t-f)/1024)}' /proc/meminfo)"
echo "session=$(systemctl is-active graphical.target 2>/dev/null) gnome-shell=$(pgrep -c gnome-shell) top3cpu=$(ps -eo comm,pcpu --sort=-pcpu | sed -n 2,4p | tr -s ' ' | tr '\n' ';')"
echo "dmesg_gpu_events=$(dmesg 2>/dev/null | grep -ciE 'gpu fault|hangcheck|\*ERROR\*.*(msm|adreno)')"
