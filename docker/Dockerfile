# Betelgeuse engine for NVIDIA Blackwell (RTX 50, sm_120): used here for Qwen4-35B-A3B (MoE expert cache,
# DFlash2 drafting, host-backed NVFP4 KV). The binary is identical to github.com/L4TN/muse-glimmer-5060ti
# (same pinned commits and patches), so one image serves both models; only the labels differ.
# Self-contained: clones Betelgeuse and BasinKV at pinned commits. No model weights inside the image.
#
#   docker build -t betelgeuse-glimmer:sm120 docker/
#   docker build --build-arg CUDA_ARCH="86;120" -t betelgeuse-glimmer:sm86-sm120 docker/   # fat binary
#
ARG CUDA_VERSION=13.3.1

FROM nvidia/cuda:${CUDA_VERSION}-devel-ubuntu24.04 AS build
ARG CUDA_ARCH=120
ARG BETELGEUSE_REPO=https://github.com/Betelgeuse-AI/Betelgeuse.git
ARG BETELGEUSE_REF=6ead97b5e6b67db10d8ab7ef3e816b1d69bc1b8b
ARG BASINKV_REPO=https://github.com/zellige-ai/basinkv.git
# Commit required by tools/server/glimmer/CMakeLists.txt (it checks three source SHA-256 hashes).
ARG BASINKV_REF=b57cbb9e32d259c71356d2ab4ae47db08f2a8854
ARG BUILD_JOBS=4
ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential cmake ninja-build git ccache libssl-dev liburing-dev pkg-config python3 ca-certificates \
    && rm -rf /var/lib/apt/lists/*

RUN set -eux; \
    for spec in "Betelgeuse ${BETELGEUSE_REPO} ${BETELGEUSE_REF}" "basinkv ${BASINKV_REPO} ${BASINKV_REF}"; do \
      set -- $spec; git init -q /src/$1; git -C /src/$1 remote add origin $2; \
      git -C /src/$1 fetch -q --depth 1 origin $3; git -C /src/$1 checkout -q FETCH_HEAD; \
    done

WORKDIR /src/Betelgeuse

# 3) Performance (math unchanged): after the 52 attention gates, also promote the spilled attn_q /
#    attn_output projections into free VRAM for decode (512 MiB headroom; 4 entries stay on the DMA ring).
#    On 12 GB cards nothing changes (no free VRAM). On the RTX 5060 Ti (PCIe 3.0 x8 host here) this removes
#    ~1.2 GB of host->GPU traffic per verification round. Disable with --build-arg GLIMMER_PROMOTE=0.
ARG GLIMMER_PROMOTE=1
COPY patches /patches
RUN if [ "$GLIMMER_PROMOTE" = "1" ]; then git apply --verbose /patches/0003-glimmer-promote-spilled-projections.patch; fi

# Compatibility source changes: three "exactly SM 8.6" gates become ">= SM 8.6". Kernels (mma.sync s8, cp.async,
# ldmatrix: all valid on sm_120), memory budgets and profiles are untouched. Each step fails the build if
# upstream changes the line, so a silent no-op patch is impossible.
# 1) glimmer.cu startup guard: "Glimmer requires an idle 12 GiB SM86 device".
RUN grep -q 'prop.major != 8 || prop.minor != 6' tools/server/glimmer/glimmer.cu \
 && sed -i 's/prop.major != 8 || prop.minor != 6/(prop.major * 10 + prop.minor) < 86/' tools/server/glimmer/glimmer.cu \
 && grep -n '(prop.major \* 10 + prop.minor) < 86' tools/server/glimmer/glimmer.cu
# 2) ggml-cuda supports_op(GGML_OP_CUSTOM): custom-dispatch ops (Glimmer's compressed FQ4 matmul, DMA,
#    BasinKV) were only accepted when cc == 860, so on other GPUs they fell back to the CPU stub and aborted
#    with "compressed FQ4 requires SM86".
RUN grep -q 'return ggml_cuda_info().devices\[dev_ctx->device\].cc == GGML_CUDA_CC_AMPERE_GA10X &&' ggml/src/ggml-cuda/ggml-cuda.cu \
 && sed -i 's/return ggml_cuda_info().devices\[dev_ctx->device\].cc == GGML_CUDA_CC_AMPERE_GA10X &&/return ggml_cuda_info().devices[dev_ctx->device].cc >= GGML_CUDA_CC_AMPERE_GA10X \&\&/' ggml/src/ggml-cuda/ggml-cuda.cu \
 && grep -n 'cc >= GGML_CUDA_CC_AMPERE_GA10X &&' ggml/src/ggml-cuda/ggml-cuda.cu
# 4) Qwen4 host-backed KV (BasinKV, --kv-host-mib): the tiled QSA selector op (lightning indexer, I32 output)
#    was only reported as supported when cc == 860, so Qwen4 contexts > 32K aborted with
#    "BEL_QSA_HOST_MIB requires a CUDA backend with tiled QSA support". Its kernels use the generic mma.cuh
#    helpers and cuBLAS (valid on sm_120).
RUN grep -q 'return info.cc == GGML_CUDA_CC_AMPERE_GA10X &&' ggml/src/ggml-cuda/lightning-indexer.cu \
 && sed -i 's/return info.cc == GGML_CUDA_CC_AMPERE_GA10X &&/return info.cc >= GGML_CUDA_CC_AMPERE_GA10X \&\&/' ggml/src/ggml-cuda/lightning-indexer.cu \
 && grep -n 'return info.cc >= GGML_CUDA_CC_AMPERE_GA10X &&' ggml/src/ggml-cuda/lightning-indexer.cu

# ggml-cuda rewrites 120 -> 120a (Blackwell FP4 tensor cores) on its own.
# No GPU driver exists at build time: libcuda.so.1 is injected at run time by the NVIDIA Container
# Toolkit, so executables are linked with --allow-shlib-undefined (same as upstream .devops/cuda.Dockerfile).
# GGML_NATIVE=OFF keeps the image portable to any x86-64 CPU with AVX2 (the GPU does the heavy work).
RUN --mount=type=cache,target=/root/.cache/ccache \
    cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
      -DGGML_CUDA=ON "-DCMAKE_CUDA_ARCHITECTURES=${CUDA_ARCH}" -DGGML_NATIVE=OFF \
      -DCMAKE_EXE_LINKER_FLAGS=-Wl,--allow-shlib-undefined \
      -DGGML_CCACHE=ON -DLLAMA_BUILD_IS_DEV=OFF \
      -DCMAKE_C_COMPILER_LAUNCHER=ccache -DCMAKE_CXX_COMPILER_LAUNCHER=ccache \
      -DCMAKE_CUDA_COMPILER_LAUNCHER=ccache \
      -DBEL_GLIMMER_BASINKV=/src/basinkv \
 && cmake --build build -j${BUILD_JOBS} --target llama-server llama-cli bel-monitor

RUN mkdir -p /opt/betelgeuse/bin /opt/betelgeuse/scripts /opt/betelgeuse/licenses \
 && cp -a build/bin/bel-server build/bin/bel-cli build/bin/bel-monitor /opt/betelgeuse/bin/ \
 && find build -name '*.so*' -exec cp -a {} /opt/betelgeuse/bin/ \; \
 && cp -a scripts/glimmer /opt/betelgeuse/scripts/ \
 && cp -a LICENSE /opt/betelgeuse/licenses/LICENSE.Betelgeuse \
 && cp -a /src/basinkv/LICENSE /opt/betelgeuse/licenses/LICENSE.BasinKV \
 && git rev-parse HEAD > /opt/betelgeuse/BETELGEUSE_COMMIT \
 && git -C /src/basinkv rev-parse HEAD > /opt/betelgeuse/BASINKV_COMMIT

FROM nvidia/cuda:${CUDA_VERSION}-runtime-ubuntu24.04
LABEL org.opencontainers.image.source="https://github.com/L4TN/qwen4-35b-a3b-5060ti" \
      org.opencontainers.image.description="Betelgeuse (llama.cpp fork: MoE expert cache, DFlash2, host-backed NVFP4 KV) for Qwen4-35B-A3B on NVIDIA sm_120 (RTX 50). No model weights." \
      org.opencontainers.image.licenses="MIT AND Apache-2.0"
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
        libgomp1 libssl3 liburing2 curl python3 ca-certificates \
    && rm -rf /var/lib/apt/lists/*
COPY --from=build /opt/betelgeuse /opt/betelgeuse
ENV PATH=/opt/betelgeuse/bin:$PATH \
    LD_LIBRARY_PATH=/opt/betelgeuse/bin:$LD_LIBRARY_PATH
EXPOSE 18080
ENTRYPOINT ["bel-server"]
CMD ["--help"]
