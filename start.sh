#!/usr/bin/env bash
# Serve the pack on every rank: the followers first, then rank 0 (the API) here; wait for the API, then one warm-up.
#   ./start.sh [extra serve flags...]   DRY_RUN=1 ./start.sh prints every rank's command and starts nothing;
#   CHECK_ONLY=1 ./start.sh runs the input and memory checks on every node and starts nothing.
# Settings: scripts/config.sh (defaults), scripts/local.sh (this cluster). Stop with ./stop.sh.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
source "$ROOT/scripts/config.sh"
need_ranks
DRY=${DRY_RUN:-0}
log() { echo "[start $(date +%H:%M:%S)] $*"; }
die() { echo "[start] $*" >&2; exit 1; }
API="http://$([[ "$HOST" == 0.0.0.0 ]] && echo 127.0.0.1 || echo "$HOST"):$PORT"   # where the API listens
AUTH=(); [[ -n "$API_KEY_FILE" ]] && AUTH=(-H "Authorization: Bearer $(cat "$API_KEY_FILE")")

# 1. The mesh: each rank's port to each neighbour, and rank 0's address as each rank reaches it. On a switchless mesh
#    every link is its own /24, so NCCL must pick each connection's port by the peer's subnet (NCCL 2.30.7 or later).
eval "$(python3 "$ROOT/scripts/mesh.py" "${RANK_HOSTS[@]}" | tr ' ' '\n')" || die "cannot plan the RoCE mesh (scripts/mesh.py)"
val() { local v="R${1}_$2"; echo "${!v}"; }

# 2. Every rank's docker command
mapfile -t ENGINE < <(engine_env)
rank_args() { # rank -> docker run arguments up to the image
  local r=$1 hca; hca=$(val "$r" HCA)
  local a=(-d --name "$CONTAINER-r$r" --gpus all --network host --ipc host --ulimit memlock=-1 --ulimit stack=67108864
    --cap-add IPC_LOCK --device /dev/infiniband --log-opt max-size=100m --log-opt max-file=3
    -v "$PACK_DIR:/pack:ro" -v "$ASSETS_DIR:/assets:ro" -v "$ENGRAM_PACKED:/engram:ro" -v "$RANK_KEY:/key/rank.key:ro")
  local x
  for x in "${ENGINE[@]}" TF_DSV41_ASSETS=/assets TF_DSV41_ENGRAM_DIR=/engram TF_RANK_SECRET_FILE=/key/rank.key \
    TF_TP_RANK="$r" TF_TP_MASTER="$(val "$r" MASTER)" TF_TP_PORT="$MASTER_PORT" TF_COMM_BACKEND="$COMM" \
    TF_TP_ROCE_HCA="$hca" TF_TP_MAILBOX_MAX_KB=1024 TF_TP_PLAN_LINK=rdma TF_TP_PLAN_PIN=auto TF_TP_ROCE_FAST=1 \
    TF_TP_PLAN_TIMEOUT=1800 NCCL_IB_HCA="$(val "$r" NCCL)" NCCL_IB_GID_INDEX="${hca##*:}" \
    NCCL_IB_SUBNET_AWARE_ROUTING=1 NCCL_IB_SUBNET_PREFIX_LEN=24; do
    a+=(-e "$x")
  done
  [[ "$COMM" == roce ]] && a+=(-e TF_TP_KERNEL_IMAGE=/opt/tensorfold/lib/tp_mailbox.fatbin)
  [[ $r == 0 ]] && a+=(-e TF_TP_LISTEN=0.0.0.0)
  [[ $r == 0 && -n "$API_KEY_FILE" ]] && a+=(-v "$API_KEY_FILE:/key/api.key:ro")
  [[ -n "$BOOT_IF" ]] && a+=(-e NCCL_SOCKET_IFNAME="$BOOT_IF")
  printf '%q ' docker run "${a[@]}" "$IMAGE"
}
SERVE=(tensorfold-dsv41 serve /pack --host "$HOST" --port "$PORT" --name "$SERVED_NAME" --context "$CONTEXT"
  --parallel "$PARALLEL" --max-tokens "$MAX_TOKENS" --temperature "$TEMPERATURE" --top-p "$TOP_P")
[[ "$THINKING" == 1 ]] && SERVE+=(--thinking) || SERVE+=(--no-thinking)
[[ "$DRAFTS" == 1 ]] || SERVE+=(--no-drafts)
[[ -n "$API_KEY_FILE" ]] && SERVE+=(--api-key-file /key/api.key)
for h in $ALLOWED_HOSTS; do SERVE+=(--allowed-host "$h"); done
SERVE+=("$@")
CMD=()
for (( r = 1; r < WORLD; r++ )); do CMD[r]="$(rank_args "$r")$(printf '%q ' tf-dsv41 follow /pack /assets)"; done
CMD[0]="$(rank_args 0)$(printf '%q ' "${SERVE[@]}")"
# The vision sidecar (images on): the checkpoint's ViT and aligner on rank 0's GPU, answering rank 0 on loopback
VISION_CMD="$(printf '%q ' docker run -d --name "$CONTAINER-vision" --init --gpus all --network host --memory=6g \
  -e VISION_PRELOAD=1 -v "$PACK_DIR:/model:ro" -v "$ROOT/tools/vision:/vision:ro" --entrypoint python3 "$IMAGE" \
  /vision/vision_encoder.py --model /model --host 127.0.0.1 --port "$VISION_PORT" \
  --max-images "$VISION_MAX_IMAGES" --max-rows "$VISION_MAX_ROWS")"
if (( DRY )); then
  [[ "$IMAGES" == 1 ]] && printf '[dry-run] vision sidecar here:\n  %s\n\n' "$VISION_CMD"
  for (( r = WORLD - 1; r >= 0; r-- )); do printf '[dry-run] rank %s %s:\n  %s\n\n' "$r" "$(where "$r")" "${CMD[r]}"; done
  exit 0
fi

# 3. Preconditions: nothing of ours running, inputs complete on every node, memory, the lock
for (( r = 0; r < WORLD; r++ )); do
  on_rank "$r" "docker ps -a --format '{{.Names}}'" | grep -qE "^$CONTAINER-(r[0-9]+|vision)\$" && die "a $CONTAINER container exists $(where "$r"): ./stop.sh first"
done
curl -s -o /dev/null --max-time 2 "$API/v1/models" && die "port $PORT already answers: another serve is up"
check_inputs() { # rank: the same check on any node
  printf 'set -e; d=%q; a=%q; e=%q; k=%q; r=%s; w=%s; img=%q
  test -f "$d/config.json" -a -f "$d/model.safetensors.index.json" || { echo "no pack at $d"; exit 1; }
  for f in rope.bin engram-token-map.bin aot/aot.json; do test -s "$a/$f" || { echo "missing asset $a/$f"; exit 1; }; done
  for l in 1 14; do test -s "$e/engram-l$l-r${r}of$w.bin" || { echo "missing $e/engram-l$l-r${r}of$w.bin"; exit 1; }; done
  test -s "$k" || { echo "no rank key $k"; exit 1; }
  docker image inspect "$img" >/dev/null 2>&1 || { echo "no image $img"; exit 1; }
  awk "/MemAvailable/ {print int(\\$2 / 1048576)}" /proc/meminfo\n' "$PACK_DIR" "$ASSETS_DIR" "$ENGRAM_PACKED" "$RANK_KEY" "$1" "$WORLD" "$IMAGE"
}
for (( r = 0; r < WORLD; r++ )); do
  m=$(on_rank "$r" "bash -c $(printf '%q' "$(check_inputs "$r")")") || die "rank $r ($(where "$r")): $m"
  log "rank $r ($(where "$r")): MemAvailable $m GiB"
  (( m >= MIN_AVAIL_GIB )) || die "rank $r has less than $MIN_AVAIL_GIB GiB available: free memory first"
done
[[ "${CHECK_ONLY:-0}" == 1 ]] && { log "CHECK_ONLY: inputs complete on every node; nothing started"; exit 0; }
if [[ -n "$LOCK_FILE" ]]; then
  what="serve $CONTAINER $(date -Is)"
  for (( r = 0; r < WORLD; r++ )); do
    on_rank "$r" "( set -o noclobber; echo '$what' > $LOCK_FILE )" 2>/dev/null && continue
    holder=$(on_rank "$r" "cat $LOCK_FILE" 2>&1)
    for (( q = 0; q < r; q++ )); do on_rank "$q" "rm -f $LOCK_FILE"; done
    die "GPU busy $(where "$r"): $holder"
  done
fi

# 4. Page cache of the pack off every node (unified memory counts it against the GPU), then launch
for (( r = 0; r < WORLD; r++ )); do
  on_rank "$r" "python3 -c 'import os,sys
for d,_,fs in os.walk(sys.argv[1]):
    for f in fs:
        p=os.path.join(d,f); fd=os.open(p,os.O_RDONLY); os.posix_fadvise(fd,0,0,os.POSIX_FADV_DONTNEED); os.close(fd)' '$PACK_DIR'" || true
done
vision_ready() { # a ping on the sidecar's own protocol: u32 length + JSON, answered by a header and an empty payload
  python3 - "127.0.0.1:$VISION_PORT" <<'PY' >/dev/null 2>&1
import json, socket, struct, sys
host, port = sys.argv[1].rsplit(":", 1)
with socket.create_connection((host, int(port)), timeout=2) as s:
    s.settimeout(2)
    s.sendall(struct.pack("<I", 13) + b'{"ping":true}')
    f = s.makefile("rb")
    (n,) = struct.unpack("<I", f.read(4))
    ok = json.loads(f.read(n)).get("ok") is True
    (m,) = struct.unpack("<Q", f.read(8))
    sys.exit(0 if ok and m == 0 else 1)
PY
}
if [[ "$IMAGES" == 1 ]]; then
  log "vision sidecar here on 127.0.0.1:$VISION_PORT"
  bash -c "$VISION_CMD" >/dev/null
  t0=$(date +%s)
  until vision_ready; do
    docker ps --format '{{.Names}}' | grep -qx "$CONTAINER-vision" ||
      { docker logs --tail 20 "$CONTAINER-vision" 2>&1; die "the vision sidecar exited (./stop.sh saves its log)"; }
    (( $(date +%s) - t0 < VISION_WAIT )) || die "the vision sidecar did not answer in $VISION_WAIT s"
    sleep 3
  done
  log "vision sidecar ready after $(( $(date +%s) - t0 )) s"
fi
for (( r = WORLD - 1; r >= 1; r-- )); do log "rank $r $(where "$r"): tf-dsv41 follow"; on_rank "$r" "${CMD[r]}" >/dev/null; done
log "rank 0 here: ${SERVE[*]}"
on_rank 0 "${CMD[0]}" >/dev/null
if [[ "$MEMGUARD_GIB" != 0 ]]; then
  g="$MEMGUARD_GIB $MEMGUARD_HOLD_S $MEMGUARD_HARD_GIB"
  for (( r = 0; r < WORLD; r++ )); do
    on_rank "$r" "cat > /tmp/$CONTAINER-memguard.sh && setsid nohup bash /tmp/$CONTAINER-memguard.sh $CONTAINER-r$r $g > /tmp/$CONTAINER-memguard-r$r.log 2>&1 < /dev/null &" < "$ROOT/scripts/memguard.sh"
  done
fi

# 5. Ready when /v1/models answers; a rank that exits first ends the wait
t0=$(date +%s)
until curl -sf --max-time 5 "${AUTH[@]}" "$API/v1/models" >/dev/null; do
  for (( r = 0; r < WORLD; r++ )); do
    on_rank "$r" "docker ps --format '{{.Names}}'" | grep -qx "$CONTAINER-r$r" ||
      { on_rank "$r" "docker logs --tail 40 $CONTAINER-r$r" 2>&1; die "rank $r exited (./stop.sh saves every log)"; }
  done
  (( $(date +%s) - t0 < ${READY_TIMEOUT_S:-3600} )) || die "not ready after ${READY_TIMEOUT_S:-3600} s"
  sleep 10
done
log "ready after $(( $(date +%s) - t0 )) s at $API"
body='{"model":"'"$SERVED_NAME"'","messages":[{"role":"user","content":"What is 17 * 23? Answer with the number only."}],"max_tokens":64,"temperature":0,"chat_template_kwargs":{"enable_thinking":false}}'
reply=$(curl -sf --max-time 600 "${AUTH[@]}" -H 'Content-Type: application/json' -d "$body" "$API/v1/chat/completions") || die "warm-up request failed"
log "warm-up: $(printf '%s' "$reply" | python3 -c 'import json,sys; r=json.load(sys.stdin)["choices"][0]; print(repr(r["message"].get("content")), r["finish_reason"])')"
