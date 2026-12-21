#!/usr/bin/env bash
# Stop every rank: save each rank's docker log into logs/, remove the containers and memory guards, drop the locks.
# Rank 0 first, so the followers see a clean stop instead of a lost peer.
set -uo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
source "$ROOT/scripts/config.sh"
need_ranks
ts=$(date +%Y%m%d-%H%M%S)
mkdir -p "$LOG_DIR"
for (( r = 0; r < WORLD; r++ )); do
  c="$CONTAINER-r$r"
  if on_rank "$r" "docker ps -a --format '{{.Names}}'" | grep -qx "$c"; then
    on_rank "$r" "docker stop -t 30 $c >/dev/null; docker logs $c 2>&1" > "$LOG_DIR/$c-$ts.log"
    on_rank "$r" "docker rm $c >/dev/null" && echo "rank $r ($(where "$r")): log in logs/$c-$ts.log"
  fi
  g=$(on_rank "$r" "cat /tmp/$CONTAINER-memguard-r$r.log 2>/dev/null; rm -f /tmp/$CONTAINER-memguard-r$r.log")
  [[ -n "$g" ]] && printf '%s\n' "$g" > "$LOG_DIR/memguard-r$r-$ts.log"
  [[ -n "$LOCK_FILE" ]] && on_rank "$r" "grep -q '^serve $CONTAINER ' $LOCK_FILE 2>/dev/null && rm -f $LOCK_FILE"
done
c="$CONTAINER-vision"   # the vision sidecar, on rank 0's node
if docker ps -a --format '{{.Names}}' | grep -qx "$c"; then
  docker logs "$c" > "$LOG_DIR/$c-$ts.log" 2>&1; docker rm -f "$c" >/dev/null && echo "vision sidecar: log in logs/$c-$ts.log"
fi
echo "stopped"
