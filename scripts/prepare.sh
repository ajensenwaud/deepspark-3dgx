#!/usr/bin/env bash
# Prepare every rank's node, run on rank 0's. Steps (default: all, in order; name one or more to run only those):
#   image   build the engine image here (docker/Dockerfile at the pins in config.sh), unless it exists
#   copy    copy the image to every other node over the link and compare layer digests
#   key     the ranks' shared key (TF_RANK_SECRET_FILE), made once here and copied to every node
#   assets  token map, AOT plan and kernels, RoPE tables into ASSETS_DIR (CPU only), then to every node
#   engram  pack every rank's Engram rows on ENGRAM_RANK's node (it holds SRC_DIR), then copy each to its rank's node
#   check   pack, assets, Engram rows and key complete on every node
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
source "$ROOT/scripts/config.sh"
need_ranks
log() { echo "[prepare $(date +%H:%M:%S)] $*"; }
die() { echo "[prepare] $*" >&2; exit 1; }
UGID="$(id -u):$(id -g)"
USER_AT="${USER}@"
mapfile -t ENGINE < <(engine_env)
ENV_ARGS=(); for x in "${ENGINE[@]}"; do ENV_ARGS+=(-e "$x"); done
eval "$(python3 "$ROOT/scripts/mesh.py" "${RANK_HOSTS[@]}" | tr ' ' '\n')"
link_of() { local v="R${1}_TO${2}"; echo "${!v}"; }   # rank p's address on the link from rank r
ENGRAM_RANK="${ENGRAM_RANK:-0}"

gen() { # a gen_assets.sh step in the image, as this user, no network
  docker run --rm --network none --user "$UGID" -e HOME=/tmp "${ENV_ARGS[@]}" \
    -v "$PACK_DIR:/pack:ro" -v "$ASSETS_DIR:/assets" "$IMAGE" /opt/assets-gen/gen_assets.sh "$@"
}

step_image() {
  if docker image inspect "$IMAGE" >/dev/null 2>&1; then log "image $IMAGE exists"; return; fi
  if ! docker image inspect "$BUILD_BASE" >/dev/null 2>&1; then
    log "building the base $BUILD_BASE from ${BASE_IMAGE%%@*}"
    DOCKER_BUILDKIT=1 docker build -f "$ROOT/docker/Dockerfile.base" -t "$BUILD_BASE" --progress=plain \
      --build-arg BASE_IMAGE="$BASE_IMAGE" "$ROOT/docker"
  fi
  log "building $IMAGE (TensorFold ${TF_COMMIT:0:12} + $(ls "$ROOT"/patches-zig/*.patch 2>/dev/null | wc -l) patches, $OPTIMIZE, sm_121)"
  DOCKER_BUILDKIT=1 docker build -f "$ROOT/docker/Dockerfile" -t "$IMAGE" --progress=plain \
    --build-arg BUILD_BASE="$BUILD_BASE" --build-arg TF_REPO="$TF_REPO" --build-arg TF_COMMIT="$TF_COMMIT" \
    --build-arg TF_TREE="$TF_TREE" --build-arg OPTIMIZE="$OPTIMIZE" --build-arg REF_TF_COMMIT="$REF_TF_COMMIT" \
    --build-arg GEN_REPO="$GEN_REPO" --build-arg GEN_COMMIT="$GEN_COMMIT" --build-arg GEN_PATCH_COMMIT="$GEN_PATCH_COMMIT" "$ROOT"
  log "patched tree: $(docker run --rm "$IMAGE" cat /opt/tensorfold/COMMIT)"
}

layers() { echo "docker image inspect --format '{{json .RootFS.Layers}}' $IMAGE"; }
step_copy() {
  local r mine; mine=$(bash -c "$(layers)")
  for (( r = 1; r < WORLD; r++ )); do
    if [[ "$(on_rank "$r" "$(layers)" 2>/dev/null)" == "$mine" ]]; then log "rank $r has $IMAGE"; continue; fi
    log "copying $IMAGE to rank $r ($(where "$r")) over the link"
    docker save "$IMAGE" | ssh -o BatchMode=yes "$USER_AT$(link_of 0 "$r")" docker load
    [[ "$(on_rank "$r" "$(layers)")" == "$mine" ]] || die "layer digests differ on rank $r"
  done
  log "layer digests equal on every node: $(echo "$mine" | sha256sum | cut -c1-12)"
}

step_key() {
  mkdir -p "$(dirname "$RANK_KEY")"
  [[ -s "$RANK_KEY" ]] || { (umask 077; head -c 64 /dev/urandom > "$RANK_KEY"); log "new rank key"; }
  chmod 600 "$RANK_KEY"
  local r
  for (( r = 1; r < WORLD; r++ )); do
    on_rank "$r" "mkdir -p '$(dirname "$RANK_KEY")' && umask 077 && cat > '$RANK_KEY' && chmod 600 '$RANK_KEY'" < "$RANK_KEY"
  done
  log "rank key on every node: $(sha256sum < "$RANK_KEY" | cut -c1-12)"
}

step_assets() {
  mkdir -p "$ASSETS_DIR"
  test -f "$PACK_DIR/config.json" -a -f "$PACK_DIR/tokenizer.json" || die "no pack config.json / tokenizer.json in $PACK_DIR"
  log "assets -> $ASSETS_DIR"
  gen token-map /pack /assets
  gen needs /assets
  gen aot /assets
  gen rope /pack /assets
  local r
  for (( r = 1; r < WORLD; r++ )); do
    on_rank "$r" "mkdir -p '$ASSETS_DIR'"
    rsync -a --delete "$ASSETS_DIR/" "$USER_AT$(link_of 0 "$r"):$ASSETS_DIR/"
  done
  log "assets on every node: $(cd "$ASSETS_DIR" && sha256sum rope.bin engram-token-map.bin aot/aot.json | sha256sum | cut -c1-12)"
}

step_engram() {
  local e=$ENGRAM_RANK r
  on_rank "$e" "test -s '$SRC_DIR/model-00047-of-00048.safetensors' -a -s '$SRC_DIR/model-00048-of-00048.safetensors' -a -s '$SRC_DIR/config.json'" ||
    die "rank $e ($(where "$e")) has no complete Engram source in $SRC_DIR"
  for (( r = 0; r < WORLD; r++ )); do
    if on_rank "$e" "test -s '$ENGRAM_PACKED/engram-l1-r${r}of$WORLD.bin' -a -s '$ENGRAM_PACKED/engram-l14-r${r}of$WORLD.bin'"; then
      log "rank $r's Engram rows already packed $(where "$e")"; continue
    fi
    log "packing rank $r of $WORLD's Engram rows $(where "$e")"
    on_rank "$e" "mkdir -p '$ENGRAM_PACKED' && docker run --rm --network none --user $UGID -e HOME=/tmp \
      -v '$SRC_DIR:/src:ro' -v '$ENGRAM_PACKED:/out' $IMAGE /opt/assets-gen/gen_assets.sh engram /src /out $r $WORLD" \
      > "$LOG_DIR/engram-r$r.log" 2>&1 || die "packing rank $r failed: $LOG_DIR/engram-r$r.log"
  done
  for (( r = 0; r < WORLD; r++ )); do
    [[ $r == "$e" ]] && continue
    log "copying rank $r's Engram rows to $(where "$r")"
    on_rank "$r" "mkdir -p '$ENGRAM_PACKED'"
    on_rank "$e" "rsync -a '$ENGRAM_PACKED'/engram-l*-r${r}of$WORLD.bin '$ENGRAM_PACKED'/engram-manifest.json \
      '$ENGRAM_PACKED'/PROVENANCE.txt '$USER_AT$(link_of "$e" "$r"):$ENGRAM_PACKED/'"
  done
  log "Engram rows on every node"
}

step_check() {
  local r q
  q="cd '$PACK_DIR' 2>/dev/null && python3 -c 'import glob,json,os; f=set(json.load(open(\"model.safetensors.index.json\"))[\"weight_map\"].values()); print(len(f), \"shards\", sum(not os.path.isfile(x) for x in f), \"missing,\", len(glob.glob(\"moe_L*.tffp6\")), \"TFQ expert files\")' || echo 'no pack'
    cd '$ASSETS_DIR' 2>/dev/null && sha256sum rope.bin engram-token-map.bin aot/aot.json | sha256sum | cut -c1-12 || echo 'no assets'
    ls '$ENGRAM_PACKED' 2>/dev/null | grep -c 'engram-l.*of$WORLD.bin' || true
    test -s '$RANK_KEY' && sha256sum < '$RANK_KEY' | cut -c1-12 || echo 'no key'
    df -h --output=pcent,avail / | tail -1"
  for (( r = 0; r < WORLD; r++ )); do log "rank $r ($(where "$r")): $(on_rank "$r" "$q" 2>&1 | paste -sd'|')"; done
  log "(fields: pack shards and missing | assets digest | Engram shard files here | key digest | disk used, free)"
}

mkdir -p "$LOG_DIR"
steps=("$@"); (( ${#steps[@]} )) || steps=(image copy key assets engram check)
for s in "${steps[@]}"; do
  declare -F "step_$s" >/dev/null || die "unknown step $s (image copy key assets engram check)"
  "step_$s"
done
