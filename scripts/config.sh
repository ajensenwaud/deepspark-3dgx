# Every pin and default of the recipe. Real hosts go in scripts/local.sh (gitignored), never here.
# shellcheck shell=bash
HERE_CFG="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# The ranks: set in scripts/local.sh. RANK_HOSTS[r] is rank r's ssh target; rank 0 (the API) is this host ('-').
RANK_HOSTS=("-")
BOOT_IF="${BOOT_IF:-}"           # an interface every node reaches the others on, for NCCL's bootstrap (empty: NCCL picks)
[[ -f "$HERE_CFG/local.sh" ]] && source "$HERE_CFG/local.sh"
WORLD=${#RANK_HOSTS[@]}

need_ranks() {
  (( WORLD >= 2 )) || { echo "set RANK_HOSTS in scripts/local.sh, e.g. RANK_HOSTS=(- user@node2 user@node3)" >&2; exit 2; }
  [[ "${RANK_HOSTS[0]}" == - ]] || { echo "rank 0 runs on this host: RANK_HOSTS[0] must be '-'" >&2; exit 2; }
}
on_rank() { # rank command...: run a shell command on that rank's node (stdin passed through)
  local h=${RANK_HOSTS[$1]}; shift
  if [[ "$h" == - ]]; then bash -c "$*"; else ssh -o BatchMode=yes "$h" "$*"; fi
}
where() { [[ "${RANK_HOSTS[$1]}" == - ]] && echo "here" || echo "on ${RANK_HOSTS[$1]}"; }

# Engine: TensorFold main at a pinned commit, plus patches-zig/ (TF_TREE: the patched tree every build must reach)
TF_REPO="${TF_REPO:-https://github.com/ashhart/TensorFold.git}"
TF_COMMIT="${TF_COMMIT:-49ed677cd5597d0d81bfb9cbb5db87d57f02eaf3}"
TF_TREE="${TF_TREE:-484fa495e0e43cab4084c7ca33dccb48871dd1df}"   # main 49ed677c + patches-zig/0001-0015
BUILD_BASE="${BUILD_BASE:-qwen4spark-zig:0.17.0}"   # Zig 0.17.0, nvcc/ptxas 13.3.73, torch 2.13, Triton 3.7.1
# BUILD_BASE is built from docker/Dockerfile.base on this image when missing
BASE_IMAGE="${BASE_IMAGE:-ghcr.io/miaai-lab/glm-5.3-flash-exl3-2x-dgx-sparks-tensorfold@sha256:14f15591eae5d6a540f09218d3852068962fe5381371bbfefe0e9194cd834529}"
OPTIMIZE="${OPTIMIZE:-ReleaseSafe}"
REF_TF_COMMIT="${REF_TF_COMMIT:-c4646171139ee8a3c38103eaa1699dad226ec12b}"
GEN_REPO="${GEN_REPO:-https://github.com/jayleaton/deepseek-v41-tensorfold-spark.git}"
GEN_COMMIT="${GEN_COMMIT:-24a84eb2cc81e297b827ba71126dafd5d755c561}"
GEN_PATCH_COMMIT="${GEN_PATCH_COMMIT:-391d677b300d9b53e64f4265a261c0b329ea58e0}"
image_hash() { # the image's tag follows its inputs
  (cd "$HERE_CFG/.." && cat docker/Dockerfile scripts/gen_assets.sh patches-zig/*.patch 2>/dev/null
   echo "$TF_COMMIT $OPTIMIZE $REF_TF_COMMIT $GEN_COMMIT $GEN_PATCH_COMMIT $BUILD_BASE") | sha256sum | cut -c1-12
}
IMAGE="${IMAGE:-deepspark-1214:${TF_COMMIT:0:8}-$(image_hash)}"

# Weights: the pack, and the release's Engram tables (shards 47 and 48 with config and index), same paths on every node
PACK="${PACK:-tfq}"   # tfq: this recipe's pack; exl3: the EXL3 2.9 bar pack, for A/B runs only
if [[ "$PACK" == tfq ]]; then
  # TFQ6 routed experts (2.5 bits) beside the release's own FP8 dense, MXFP4 drafter, BF16 head and vision tower
  PACK_ID="${PACK_ID:-ajensenwaud/DeepSeek-V4.1-Flash-1214-TFQ6}"
  PACK_REV="${PACK_REV:-49b809e06bd27d5535034942d0dab724ac7f6b19}"
  PACK_DIR="${PACK_DIR:-$HOME/models/DeepSeek-V4.1-Flash-1214-TFQ6}"
else
  # Mia-AiLab's 1214 pack. It keeps engram.wkv and four indexer.wk in fp16 (patch 0002, TF_DSV41_FLOAT_LINEAR=1).
  PACK_ID="${PACK_ID:-Mia-AiLab/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw}"
  PACK_REV="${PACK_REV:-deadcf390b3057d7d4b359ba26dc42fb9a071635}"
  PACK_DIR="${PACK_DIR:-$HOME/models/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw-mia}"
fi
DENSE_MXFP4="${DENSE_MXFP4:-0}"   # tfq: the release's FP8 dense made MXFP4 at load (0 off, 1 shared, 2 +attention, 3 all)
HEAD_FP8="${HEAD_FP8:-0}"         # tfq: the BF16 head as stored (0), FP8 (1) or MXFP4 (2)
SRC_ID="${SRC_ID:-deepseek-ai/DeepSeek-V4.1-Flash-1214}"
SRC_REV="${SRC_REV:-8108c1f477ea07125394e8be834696f6f9b13cfe}"
SRC_DIR="${SRC_DIR:-$HOME/models/DeepSeek-V4.1-Flash-1214-src}"   # needed on the node that packs Engram only

# Generated inputs, the same path on every node
STATE_ROOT="${STATE_ROOT:-$HOME/.cache/deepspark-1214}"
CONTEXT="${CONTEXT:-1048576}"          # a request's positions at most
PARALLEL="${PARALLEL:-4}"              # live slots (requests at once)
IMAGES="${IMAGES:-1}"                  # 1: image input (the AOT plan gains image segments, so assets differ); 0: text only
IMG_TAG=""; [[ "$IMAGES" == 1 ]] && IMG_TAG=-img
ASSETS_DIR="${ASSETS_DIR:-$STATE_ROOT/assets/${TF_COMMIT:0:8}-$PACK-w${WORLD}-ctx${CONTEXT}-s${PARALLEL}$IMG_TAG}"
ENGRAM_PACKED="${ENGRAM_PACKED:-$STATE_ROOT/engram-${SRC_REV:0:8}-w${WORLD}}"   # engram-l<L>-r<R>of<W>.bin
RANK_KEY="${RANK_KEY:-$STATE_ROOT/rank.key}"   # TF_RANK_SECRET_FILE: the same owner-only key on every node

# Serve
PORT="${PORT:-8888}"
HOST="${HOST:-127.0.0.1}"              # another address needs API_KEY_FILE (the engine refuses keyless LAN serving)
API_KEY_FILE="${API_KEY_FILE:-}"       # a file holding the API key, read by the server
ALLOWED_HOSTS="${ALLOWED_HOSTS:-}"     # extra Host names a 127.0.0.1 bind accepts (e.g. a tunnel's), space-separated
SERVED_NAME="${SERVED_NAME:-DeepSeek-V4.1-Flash-1214}"
POOL="${POOL:-$CONTEXT}"               # positions the slots share (TF_DSV41_POOL_TOKENS)
MAX_TOKENS="${MAX_TOKENS:-32768}"
THINKING="${THINKING:-1}"
TEMPERATURE="${TEMPERATURE:-1.0}"      # the vendor's sampling
TOP_P="${TOP_P:-1.0}"
DRAFTS="${DRAFTS:-1}"                  # DSpark, the checkpoint's own draft blocks
GRAPHS="${GRAPHS:-1}"
VISION_PORT="${VISION_PORT:-18950}"    # images: the vision sidecar (tools/vision, Mia AI Lab's) on rank 0's node
VISION_MAX_IMAGES="${VISION_MAX_IMAGES:-50}"
VISION_MAX_ROWS="${VISION_MAX_ROWS:-40000}"  # image rows of one request together
VISION_WAIT="${VISION_WAIT:-300}"      # seconds for the sidecar to load and answer
COMM="${COMM:-roce}"
MASTER_PORT="${MASTER_PORT:-29630}"
CONTAINER="${CONTAINER:-deepspark-1214}"   # -r<rank> on each node
LOG_DIR="${LOG_DIR:-$HERE_CFG/../logs}"
LOCK_FILE="${LOCK_FILE:-}"             # a GPU lock file the start takes atomically on every node (empty: none)
MIN_AVAIL_GIB="${MIN_AVAIL_GIB:-100}"  # refuse to start below this MemAvailable on any node
MEMGUARD_GIB="${MEMGUARD_GIB:-2.5}"    # stop a rank whose node stays under this for MEMGUARD_HOLD_S (0: off)
MEMGUARD_HOLD_S="${MEMGUARD_HOLD_S:-4}"
MEMGUARD_HARD_GIB="${MEMGUARD_HARD_GIB:-1}"
NON_BOS_GUARD="${NON_BOS_GUARD:-1}"    # 1: the fix for 1214's garbled short replies (TensorFold #10967); 0: the weights as released
PREFILL="${PREFILL:-replay}"
SESSIONS="${SESSIONS:-1}"
SESSION_SLOTS="${SESSION_SLOTS:-1}"    # the prompt cache with several slots: follow-up turns read only what is new (0: off)

# The family's settings, identical on every rank and in the AOT plan. Lossless only: no expert pruning.
engine_env() {
  local e=(
    TF_EXPERIMENTAL=deepseek TF_TP_WORLD="$WORLD"
    TF_DSV41_CONTEXT="$CONTEXT" TF_DSV41_SLOTS="$PARALLEL" TF_DSV41_POOL_TOKENS="$POOL"
    TF_DSV41_DRAFTS="$DRAFTS" TF_DSV41_SLOT_DRAFTS="$DRAFTS"
    TF_DSV41_GRAPHS="$GRAPHS" TF_DSV41_PREFILL="$PREFILL" TF_DSV41_KV_SPLIT=1
    TF_DS_NON_BOS_GUARD="$NON_BOS_GUARD"
    TF_DSV41_SESSIONS="$SESSIONS" TF_DSV41_SESSION_SLOTS="$SESSION_SLOTS" TF_DSV41_SAMPLING=1
  )
  if [[ "$PACK" == tfq ]]; then
    e+=(TF_DSV41_DENSE_MXFP4="$DENSE_MXFP4" TF_DSV41_HEAD_FP8="$HEAD_FP8")
  else
    e+=(TF_DSV41_FLOAT_LINEAR=1)   # the pack keeps engram.wkv and some indexer.wk in fp16 (patch 0002)
  fi
  # images: image positions take the checkpoint's own router bias (bias_vl), as Mia's recipe serves them
  [[ "$IMAGES" == 1 ]] && e+=(TF_DSV41_IMAGES=native TF_DSV41_BIAS_VL=1 TF_DSV41_VISION_ADDR="127.0.0.1:$VISION_PORT"
    TF_DSV41_VISION_MAX_IMAGES="$VISION_MAX_IMAGES" TF_DSV41_VISION_MAX_ROWS="$VISION_MAX_ROWS")
  printf '%s\n' "${e[@]}"
}
