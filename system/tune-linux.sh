#!/usr/bin/env bash
# Machine-wide Linux settings that help LLM inference.
#
# Dry run by default: prints what it would change. Apply with:
#   sudo ./system/tune-linux.sh --apply
# Settings do not persist across reboots (by design; nothing is written to /etc).
#
# What and why:
#   cpufreq governor = performance   decode is latency-sensitive; avoid clock ramp-up
#   vm.swappiness = 10               keep model pages in RAM instead of swapping them
#   kernel.numa_balancing = 0        stop page migration churn on multi-socket boxes
#   memlock ulimit hint              lets `llmos run --mlock` pin weights in RAM
#
# Deliberately NOT changed: transparent hugepages. Measured on our benchmark VM,
# hugepage-backed weights were slightly slower; test on your hardware first.
set -euo pipefail

APPLY=0
[[ "${1:-}" == "--apply" ]] && APPLY=1
if [[ $APPLY == 1 && $EUID -ne 0 ]]; then
  echo "run with sudo to apply" >&2
  exit 1
fi

change() {  # change <description> <file> <value>
  local desc=$1 file=$2 value=$3
  if [[ ! -w "$file" && $APPLY == 1 ]] || [[ ! -e "$file" ]]; then
    echo "skip   $desc ($file not available)"
    return
  fi
  local cur
  cur=$(cat "$file" 2>/dev/null || echo "?")
  if [[ "$cur" == *"[$value]"* || "$cur" == "$value" ]]; then
    echo "ok     $desc = $value"
  elif [[ $APPLY == 1 ]]; then
    echo "$value" > "$file" && echo "set    $desc: $cur -> $value"
  else
    echo "would  $desc: $cur -> $value"
  fi
}

for gov in /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor; do
  [[ -e "$gov" ]] || { echo "skip   cpu governor (no cpufreq; common in VMs)"; break; }
  change "governor $(basename "$(dirname "$(dirname "$gov")")")" "$gov" performance
done
change "vm.swappiness" /proc/sys/vm/swappiness 10
change "kernel.numa_balancing" /proc/sys/kernel/numa_balancing 0

echo "info   memlock limit: $(ulimit -l) (for --mlock use 'ulimit -l unlimited' or limits.conf)"
echo "info   hugepages: $(cat /sys/kernel/mm/transparent_hugepage/enabled 2>/dev/null || echo n/a)"
[[ $APPLY == 1 ]] || echo "(dry run; re-run with sudo and --apply to change settings)"
