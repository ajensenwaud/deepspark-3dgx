# The recipe's engine image: TensorFold main's DeepSeek-V4.1 CUDA build at a pinned commit plus patches-zig/, and the
# pinned tools that generate the engine's assets (RoPE tables, Triton AOT kernels). Nothing here runs on the host.
# Build context: the recipe root (scripts/prepare.sh passes every pin as a build argument).
ARG BUILD_BASE=qwen4spark-zig:0.17.0
FROM ${BUILD_BASE}

ARG TF_REPO=https://github.com/ashhart/TensorFold.git
ARG TF_COMMIT=49ed677cd5597d0d81bfb9cbb5db87d57f02eaf3
ARG TF_TREE=
ARG OPTIMIZE=ReleaseSafe
ARG SM=121
ARG ZIG_JOBS=12
ARG XGRAMMAR_TAG=v0.2.8
# Asset generators: TensorFold's Python line (the reference arithmetic the RoPE and Triton generators import), the three
# DeepSeek patches on it, and the generator scripts, each from a fixed commit and checked against pinned SHA-256 values.
ARG REF_TF_COMMIT=c4646171139ee8a3c38103eaa1699dad226ec12b
ARG GEN_REPO=https://github.com/jayleaton/deepseek-v41-tensorfold-spark.git
ARG GEN_COMMIT=24a84eb2cc81e297b827ba71126dafd5d755c561
ARG GEN_PATCH_COMMIT=391d677b300d9b53e64f4265a261c0b329ea58e0
ARG GEN_SUM_1=e6d83093bd29fb41d406487ce4abe48a0c0a9bee23998fd4758b195d4c9ce625
ARG GEN_SUM_2=f03c5095e529d88ac778caba79d8f6d396ed4ad76c744469fc7940643059088d
ARG GEN_SUM_3=76f147c74337aab4e419753842b7116d7040d958ade733972dace4dc4b69e553

SHELL ["/bin/bash", "-o", "pipefail", "-c"]
ENV ZIG_GLOBAL_CACHE_DIR=/tmp/zig-global

# 1. The engine at the pinned commit, then patches-zig/ in order; the patched tree must equal TF_TREE when set.
COPY patches-zig/ /opt/recipe-patches/
RUN git init -q /opt/tensorfold/src && cd /opt/tensorfold/src \
    && git fetch -q --depth=1 "$TF_REPO" "$TF_COMMIT" && git -c advice.detachedHead=false checkout -q FETCH_HEAD \
    && test "$(git rev-parse HEAD)" = "$TF_COMMIT" \
    && for p in $(ls /opt/recipe-patches/*.patch 2>/dev/null | sort); do echo "patch: $p"; git apply --index --whitespace=nowarn "$p"; done \
    && tree=$(git write-tree) && echo "$TF_COMMIT $tree" > /opt/tensorfold/COMMIT \
    && { [ -z "$TF_TREE" ] || [ "$tree" = "$TF_TREE" ] || { echo "patched tree $tree, expected $TF_TREE" >&2; exit 1; }; }

# 2. rank 0's server and the followers (tensorfold-dsv41, tf-dsv41), sm_121 images, RoCE mailbox kernel.
RUN --mount=type=cache,target=/tmp/zig-global cd /opt/tensorfold/src \
    && zig build dsv41-serve -j"$ZIG_JOBS" -Doptimize="$OPTIMIZE" -Dsm="$SM" \
       -Dnvcc=/usr/local/cuda/bin/nvcc -Ddsv41-nvcc=/usr/local/cuda/bin/nvcc -Dtp-nvcc=/usr/local/cuda/bin/nvcc \
       --prefix /opt/tensorfold

# 2b. The RoCE mailbox kernel: the family loads it from TF_TP_KERNEL_IMAGE and the serve build embeds none.
RUN mkdir -p /opt/tensorfold/lib && cd /opt/tensorfold/src/zig/src/fabric/tp \
    && /usr/local/cuda/bin/nvcc -fatbin -O3 -std=c++17 -gencode=arch=compute_${SM},code=sm_${SM} \
       -o /opt/tensorfold/lib/tp_mailbox.fatbin mailbox.cu

# 3. CPU-only asset tools: token map, AOT plan (aot-needs), Engram packer (any world).
RUN --mount=type=cache,target=/tmp/zig-global cd /opt/tensorfold/src \
    && zig build dsv41-assets dsv41-engram-pack -j"$ZIG_JOBS" -Doptimize="$OPTIMIZE" --prefix /opt/tensorfold

# 4. libtfgrammar (structured output, named and required tool calls) from xgrammar at a pinned tag.
RUN --mount=type=cache,target=/tmp/zig-global git -c advice.detachedHead=false clone -q --depth=1 \
       --branch "$XGRAMMAR_TAG" --recurse-submodules --shallow-submodules https://github.com/mlc-ai/xgrammar /opt/xgrammar \
    && cd /opt/tensorfold/src && zig build grammar -j"$ZIG_JOBS" -Dxgrammar=/opt/xgrammar --prefix /opt/tensorfold \
    && mkdir -p /opt/tensorfold/lib && mv /opt/tensorfold/native/lib/libtfgrammar.so /opt/tensorfold/lib/ \
    && rm -rf /opt/xgrammar /opt/tensorfold/native

# 5. Asset generators (build-time tools; the serve never imports them).
RUN git init -q /opt/assets-gen/ref && cd /opt/assets-gen/ref \
    && git fetch -q --depth=1 https://github.com/ashhart/TensorFold.git "$REF_TF_COMMIT" \
    && git -c advice.detachedHead=false checkout -q FETCH_HEAD && test "$(git rev-parse HEAD)" = "$REF_TF_COMMIT" \
    && git init -q /opt/assets-gen/tools && cd /opt/assets-gen/tools \
    && git fetch -q --depth=1 "$GEN_REPO" "$GEN_COMMIT" "$GEN_PATCH_COMMIT" \
    && git -c advice.detachedHead=false checkout -q "$GEN_COMMIT" && test "$(git rev-parse HEAD)" = "$GEN_COMMIT" \
    && mkdir /tmp/gp && git archive "$GEN_PATCH_COMMIT" patches | tar -x -C /tmp/gp \
    && (cd /tmp/gp/patches && printf '%s  %s\n' "$GEN_SUM_1" 0001-spark-stack-060.patch "$GEN_SUM_2" \
         0002-deepseek-v41-family.patch "$GEN_SUM_3" 0003-dsv41-literal-added-tokens.patch | sha256sum --strict -c -) \
    && for p in 0001-spark-stack-060 0002-deepseek-v41-family 0003-dsv41-literal-added-tokens; do \
         git -C /opt/assets-gen/ref apply --whitespace=nowarn "/tmp/gp/patches/$p.patch"; done \
    && rm -rf /tmp/gp \
    && test -f /opt/assets-gen/ref/src/tensorfold/families/deepseek_v41/cuda/rope.py \
    && printf 'reference ashhart/TensorFold %s + patches@%s\ngenerators %s %s\n' \
         "$REF_TF_COMMIT" "$GEN_PATCH_COMMIT" "$GEN_REPO" "$GEN_COMMIT" > /opt/assets-gen/SOURCE.txt

COPY scripts/gen_assets.sh /opt/assets-gen/gen_assets.sh
ENV PATH=/opt/tensorfold/bin:$PATH \
    TF_EXPERIMENTAL=deepseek
LABEL org.opencontainers.image.title="tensorfold-dsv41" tf.commit="$TF_COMMIT" tf.optimize="$OPTIMIZE"
WORKDIR /work
ENTRYPOINT []
