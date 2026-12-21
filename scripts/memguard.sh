#!/usr/bin/env bash
# Stops container $1 when this node's MemAvailable stays under $2 GiB for $3 seconds, or at once under $4 GiB.
# A dip that recovers is logged, not acted on. Exits when the container is gone.
set -u
name=$1 floor=$2 hold=$3 hard=$4
below=0
while docker inspect -f '{{.State.Running}}' "$name" 2>/dev/null | grep -q true; do
  avail=$(awk '/MemAvailable/ {printf "%.2f", $2 / 1048576}' /proc/meminfo)
  if awk -v a="$avail" -v h="$hard" 'BEGIN {exit !(a < h)}'; then
    echo "$(date -Is) $avail GiB < hard floor $hard: stopping $name"; docker stop -t 5 "$name"; exit 0
  fi
  if awk -v a="$avail" -v f="$floor" 'BEGIN {exit !(a < f)}'; then
    below=$((below + 1)); echo "$(date -Is) $avail GiB < $floor ($below s)"
    (( below >= hold )) && { echo "$(date -Is) held under $floor for $hold s: stopping $name"; docker stop -t 5 "$name"; exit 0; }
  else
    (( below > 0 )) && echo "$(date -Is) recovered: $avail GiB"
    below=0
  fi
  sleep 1
done
