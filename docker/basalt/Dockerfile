# Basalt (https://github.com/jesdga95/basalt, MIT) from the official release archive, pinned by SHA-256.
# RTX 50 only (sm_120). No model weights inside. Takes ~2 min: nothing is compiled here.
#   docker build -t basalt:0.11.0 docker/basalt/
#
# To update: change BASALT_VERSION and BASALT_SHA256 (sha256 of the linux-x64 archive in the release's release.json).
ARG CUDA_VERSION=13.3.1
FROM nvidia/cuda:${CUDA_VERSION}-runtime-ubuntu24.04

ARG BASALT_VERSION=0.11.0
ARG BASALT_SHA256=393250d0c20e77e64867fb1edc11b9703d5d31d4ea129343b500070515854fdc
ARG UV_VERSION=0.11.32
ENV DEBIAN_FRONTEND=noninteractive

# The base image carries cuBLAS 13, the only CUDA library the archive does not include.
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates curl python3 python3-venv \
    && rm -rf /var/lib/apt/lists/*

RUN set -eux; \
    f="basalt-v${BASALT_VERSION}-linux-x64"; \
    curl -fsSL -o /tmp/basalt.tar.gz "https://github.com/jesdga95/basalt/releases/download/v${BASALT_VERSION}/$f.tar.gz"; \
    echo "${BASALT_SHA256}  /tmp/basalt.tar.gz" | sha256sum -c -; \
    mkdir -p /opt/basalt; tar xzf /tmp/basalt.tar.gz -C /opt/basalt --strip-components=1; rm /tmp/basalt.tar.gz; \
    python3 -m venv /tmp/uv; /tmp/uv/bin/pip install -q "uv==${UV_VERSION}"; \
    cd /opt/basalt; \
    UV_PYTHON=/usr/bin/python3 UV_PYTHON_PREFERENCE=only-system UV_PYTHON_DOWNLOADS=never UV_LINK_MODE=copy \
      /tmp/uv/bin/uv sync --frozen --no-cache; \
    rm -rf /tmp/uv; chmod -R a+rX /opt/basalt; \
    .venv/bin/python -c "import serve.doctor"

# HOME=/data: the server keeps its logs and the learned expert profile there (mounted by scripts/basalt-run.sh).
ENV HOME=/data PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PATH=/opt/basalt/bin:$PATH
WORKDIR /opt/basalt
EXPOSE 18080
ENTRYPOINT ["basalt"]
CMD ["doctor"]
