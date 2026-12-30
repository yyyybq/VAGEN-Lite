#!/bin/bash
# cores in use by the account (the global rule's command)
a=$(awk '/^usage_usec/{print $2}' /sys/fs/cgroup/cpu.stat); sleep 5; b=$(awk '/^usage_usec/{print $2}' /sys/fs/cgroup/cpu.stat); echo "raw $a $b"; awk -v a=$a -v b=$b 'BEGIN{printf "cores in use %.1f of 14\n", (b-a)/5e6}'
ps -u "$(id -u)" -o pcpu= | awk '{s+=$1} END{printf "sum of ps pcpu %.0f%%\n", s}'
