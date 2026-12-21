#!/usr/bin/env bash
# Download the weights, pinned, with curl only (scripts/fetch_hf_pinned.sh checks every large file against the Hub's
# sha256). Resumable: run it again after an interruption.
#   1. the pack (PACK_ID @ PACK_REV) here, then copied to every other rank over the link, at the same path
#   2. the release's Engram tables (shards 47 and 48, config and index) on ENGRAM_RANK's node only, for prepare.sh
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
source "$ROOT/scripts/config.sh"
need_ranks
log() { echo "[fetch $(date +%H:%M:%S)] $*"; }
die() { echo "[fetch] $*" >&2; exit 1; }
[[ -n "$PACK_REV" ]] || die "no PACK_REV pinned in scripts/config.sh"
eval "$(python3 "$ROOT/scripts/mesh.py" "${RANK_HOSTS[@]}" | tr ' ' '\n')"
link_of() { local v="R${1}_TO${2}"; echo "${!v}"; }
F="$ROOT/scripts/fetch_hf_pinned.sh"

log "$PACK_ID @ ${PACK_REV:0:12} -> $PACK_DIR"
for pass in 1 2 3; do   # a file that fails its sha256 is fetched again on the next pass
  "$F" "$PACK_ID" "$PACK_REV" "$PACK_DIR" | tail -1 && break
  [[ $pass == 3 ]] && die "the pack did not complete: run scripts/fetch_pack.sh again"
done
for (( r = 1; r < WORLD; r++ )); do
  log "copying the pack to rank $r ($(where "$r")) over the link"
  on_rank "$r" "mkdir -p '$PACK_DIR'"
  rsync -a --partial --exclude '.tree.json' --exclude '.list' "$PACK_DIR/" "${USER}@$(link_of 0 "$r"):$PACK_DIR/"
done
if [[ "$PACK" == tfq ]]; then   # every rank's copy against the measured pack: size and sha256 a file
  M=(scripts/pack_manifest.py scripts/pack-manifest.json)
  for (( r = 0; r < WORLD; r++ )); do
    on_rank "$r" "mkdir -p '$STATE_ROOT'"
    (( r == 0 )) || rsync -a "${M[@]/#/$ROOT/}" "${USER}@$(link_of 0 "$r"):$STATE_ROOT/"
    d=$( (( r == 0 )) && echo "$ROOT/scripts" || echo "$STATE_ROOT")
    out=$(on_rank "$r" "python3 '$d/pack_manifest.py' check '$PACK_DIR' '$d/pack-manifest.json' 2>&1 | tail -3; exit \${PIPESTATUS[0]}") ||
      die "rank $r ($(where "$r")): the pack differs from scripts/pack-manifest.json: $out"
    log "rank $r ($(where "$r")): $out"
  done
fi

e=${ENGRAM_RANK:-0}
log "$SRC_ID @ ${SRC_REV:0:12}: Engram shards 47-48 -> $SRC_DIR $(where "$e") (about 203 GB)"
for pass in 1 2 3; do
  on_rank "$e" "INCLUDE='^(config\.json|model\.safetensors\.index\.json|model-0004[78]-of-00048\.safetensors)\$' \
    bash -s -- '$SRC_ID' '$SRC_REV' '$SRC_DIR'" < "$F" | tail -1 && break
  [[ $pass == 3 ]] && die "the Engram shards did not complete: run scripts/fetch_pack.sh again"
done
log "done: pack on every rank, Engram source $(where "$e"); next: scripts/prepare.sh"
