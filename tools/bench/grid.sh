#!/usr/bin/env bash
# The decode grid on the running serve: 1 and 4 streams, greedy and T=1.0, drafted and plain, the fixed panel.
#   tools/bench/grid.sh ARM      writes results/ARM/ (run on the head, beside the serve, nothing else on the GPUs)
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
source "$ROOT/scripts/config.sh"
ARM=${1:?usage: grid.sh ARM}
OUT="$ROOT/results/$ARM"; mkdir -p "$OUT"
U="http://127.0.0.1:$PORT"; P="$ROOT/tools/bench/decode_probe.py"; TAG=${TAG:-dsk1214}
docker exec "$CONTAINER-r0" cat /opt/tensorfold/COMMIT > "$OUT/tensorfold-commit.txt"
{ echo "image $IMAGE"; echo "pack $PACK_ID@$PACK_REV"; echo "world $WORLD context $CONTEXT parallel $PARALLEL pool $POOL"
  echo "comm $COMM drafts $DRAFTS graphs $GRAPHS"; engine_env; } > "$OUT/serve-config.txt"
docker logs "$CONTAINER-r0" 2>&1 | grep -E 'tp roce|multirank|tp: rank 0 of|loaded in' > "$OUT/transport.txt" || true
curl -s "$U/health" > "$OUT/health-before.json"
cell() { local name=$1; shift; echo "== $name $(date +%T)"; python3 "$P" --base-url "$U" --tag "$TAG" --tokens 512 --repeat 3 --out "$OUT/$name.json" "$@" | tail -4; }
cell c1-drafted-t0
cell c1-plain-t0 --extra-body '{"draft": false}'
cell c1-drafted-t1 --temperature 1.0 --extra-body '{"top_p": 1.0}'
cell c1-plain-t1 --temperature 1.0 --extra-body '{"top_p": 1.0, "draft": false}'
cell c4-drafted-t0 --concurrency 4
cell c4-drafted-t1 --concurrency 4 --temperature 1.0 --extra-body '{"top_p": 1.0}'
curl -s "$U/health" > "$OUT/health-after.json"
python3 - "$OUT" <<'EOF'
import json, sys, glob, os
for f in sorted(glob.glob(os.path.join(sys.argv[1], "c*.json"))):
    s = json.load(open(f))["summary"]
    agg = s.get("aggregate_tps_median")
    wl = " ".join(f"{k} {v:.1f}" for k, v in (s.get("by_workload") or {}).items() if v)
    print(f"SUMMARY {os.path.basename(f)[:-5]}: {s['decode_tps_median']:.1f} tok/s/stream"
          + (f", {agg:.1f} aggregate" if agg else "") + f" | {wl}")
EOF
