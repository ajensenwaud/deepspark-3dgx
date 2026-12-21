#!/usr/bin/env bash
# The engine's assets (TF_DSV41_ASSETS and the Engram row shards), generated inside the recipe image. CPU only.
#   gen_assets.sh token-map PACK OUT     engram-token-map.bin from the pack's tokenizer.json and config.json
#   gen_assets.sh needs OUT              sigs.json (the engine's fixture) and needs.json for the serving env
#   gen_assets.sh aot OUT                aot/: every variant in needs.json, compiled for sm_121 (Triton + ptxas)
#   gen_assets.sh rope PACK OUT          rope.bin: TF_DSV41_CONTEXT + 4096 rows (main reads one 3,840-row prefill past it)
#   gen_assets.sh engram SRC OUT R W     engram-l<L>-r<R>of<W>.bin from the release's Engram shards in SRC, then verified
# The serving env (TF_TP_WORLD, TF_DSV41_CONTEXT, TF_DSV41_SLOTS, TF_DSV41_DRAFTS, ...) must be set for `needs`.
set -euo pipefail
TF=/opt/tensorfold
GEN=/opt/assets-gen
TOOLS=$GEN/tools/engine/zig/tools/zig
REF=$GEN/ref/src
export TRITON_PTXAS_PATH=/usr/local/cuda/bin/ptxas TRITON_PTXAS_BLACKWELL_PATH=/usr/local/cuda/bin/ptxas
export TRITON_CACHE_DIR=${TRITON_CACHE_DIR:-/tmp/triton} HOME=${HOME:-/tmp}

prov() { # one provenance line per generated file
  local out=$1; shift
  printf '%s\t%s\n' "$(date -u +%FT%TZ)" "$*" >> "$out/PROVENANCE.txt"
}

cmd=${1:?usage: gen_assets.sh token-map|needs|aot|rope|engram ...}; shift
case "$cmd" in
  token-map)
    pack=$1 out=$2; mkdir -p "$out"
    "$TF/bin/tf-dsv41-token-map" --tokenizer "$pack/tokenizer.json" --config "$pack/config.json" \
      --output "$out/engram-token-map.bin"
    prov "$out" "engram-token-map.bin sha256=$(sha256sum < "$out/engram-token-map.bin" | cut -c1-64)" \
      "by tf-dsv41-token-map @ $(cat $TF/COMMIT)"
    ;;
  needs)
    out=$1; mkdir -p "$out"
    cp "$TF/src/zig/src/families/deepseek_v41/fixtures/aot-sigs.json" "$out/sigs.json"
    "$TF/bin/tf-dsv41-assets" aot-needs "$out/sigs.json" "$out/needs.json"
    env | grep -E '^TF_(TP_WORLD|DSV41_)' | sort > "$out/needs.env"
    prov "$out" "needs.json variants=$(grep -c '"fn"' "$out/needs.json") env=$(paste -sd' ' "$out/needs.env")"
    ;;
  aot)
    out=$1; mkdir -p "$out/aot"
    python3 "$TOOLS/triton_fill.py" compile --py "$REF" --needs "$out/needs.json" \
      --options "$TOOLS/dsv41_triton_options.json" --arch 121 --have "$out/aot" --out "$out/aot" | tee "$out/aot-fill.json"
    prov "$out" "aot/ kernels=$(grep -c '"hash"' "$out/aot/aot.json") triton=$(python3 -c 'import triton;print(triton.__version__)')" \
      "ptxas=$(/usr/local/cuda/bin/ptxas --version | tail -1) $(paste -sd' ' $GEN/SOURCE.txt)"
    ;;
  rope)
    pack=$1 out=$2; mkdir -p "$out"
    PYTHONPATH="$REF" python3 "$TOOLS/dsv41_rope_tables.py" --config "$pack/config.json" --rows $((${TF_DSV41_CONTEXT:-4096} + 4096)) --out "$out/rope.bin"
    prov "$out" "rope.bin rows=$((${TF_DSV41_CONTEXT:-4096} + 4096)) sha256=$(sha256sum < "$out/rope.bin" | cut -c1-64)" \
      "torch=$(python3 -c 'import torch;print(torch.__version__)') $(paste -sd' ' $GEN/SOURCE.txt)"
    ;;
  engram)
    src=$1 out=$2 rank=$3 world=$4; mkdir -p "$out"
    "$TF/bin/tf-dsv41-engram-pack" pack "$src" "$out" --rank "$rank" --world "$world"
    "$TF/bin/tf-dsv41-engram-pack" verify "$src" "$out" --rank "$rank" --world "$world"
    prov "$out" "engram rank $rank of $world packed and verified by tf-dsv41-engram-pack @ $(cat $TF/COMMIT)"
    ;;
  *) echo "unknown command $cmd" >&2; exit 2 ;;
esac
