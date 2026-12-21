#!/usr/bin/env bash
# Pack R: the release's dense, drafter, head and vision tensors (strip_release.py) beside the backbone's
# TFQ6 routed experts (moe_L00-39.tffp6). The engine reads it as the release with TFQ experts.
# Usage: assemble_r.sh SRC_DIR DENSE_DIR EXPERTS_DIR OUT_DIR
set -euo pipefail
src=$1 dense=$2 experts=$3 out=$4
layers=$(python3 -c 'import json,sys; c=json.load(open(sys.argv[1])); print(c.get("text_config", c)["num_hidden_layers"])' "$src/config.json")
mkdir -p "$out"
for f in config.json tokenizer.json tokenizer_config.json chat_template.jinja LICENSE; do
  [[ -f $src/$f ]] && cp -f "$src/$f" "$out/"
done
cp -f "$dense"/model-*.safetensors "$dense/model.safetensors.index.json" "$out/"
for ((l = 0; l < layers; l++)); do
  f=$(printf 'moe_L%02d.tffp6' "$l")
  ln -f "$experts/$f" "$out/$f" 2>/dev/null || cp -f "$experts/$f" "$out/$f"
done
# the drafter's experts stay the release's MXFP4; no TFQ dense shard in this pack
n=$(ls "$out"/moe_L*.tffp6 | wc -l)
[[ $n -eq $layers ]] || { echo "expected $layers expert files, found $n" >&2; exit 1; }
[[ -z $(ls "$out"/tfq6-*.tffp6 2>/dev/null) ]] || { echo "a TFQ dense shard is in $out" >&2; exit 1; }
echo "pack R: $(du -sh "$out" | cut -f1) in $out"
