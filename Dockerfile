# syntax=docker/dockerfile:1.7

ARG CUDA_VERSION=12.6.3
ARG UBUNTU_VERSION=24.04

FROM nvidia/cuda:${CUDA_VERSION}-devel-ubuntu${UBUNTU_VERSION}

ARG SVT_AV1_VERSION=4.3.0
ARG SVT_AV1_SHA256=687da7bc19b7f1bc8a18325d4ce2a468ecb41e3e59a807a5bd3393c537c95363
ARG HF_REVISION=46b79520946ac67dec94d1566490690953c7debc
ARG TCDECODER_SHA256=e224bdcf2f52745cbf4d393ff5374c2ba09e90285d5d19062d2bf63b915b6161
ARG TURBO_DIT_SHA256=7862b92178176fa3aebc34c6c071daca6b56ab1dddb8e7ff9a01c47f5226ec8b
ARG TURBO_LQ_SHA256=e77b378ae12342eefbb58f924256f362a151b93ce73dd32808fcdaca9c051496
ARG PROMPT_SHA256=4601107a11e4e11a936a6b79df579e54dbc99872132bf542151f0ffd65b4b1ef

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PATH="/opt/venv/bin:${PATH}" \
    PYTHONPATH=/app \
    WORKER_INPUT_DIR=/input \
    WORKER_OUTPUT_DIR=/output \
    WORKER_STATE_DIR=/state \
    FLASHVSRPLUS_MODEL_ROOT=/app \
    FLASHVSRPLUS_CACHE_DIR=/state/cache \
    FLASHVSRPLUS_DEVICE=cuda:0 \
    FLASHVSRPLUS_CHUNK_SECONDS=60 \
    FLASHVSRPLUS_LEAD_IN_FRAMES=128

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        build-essential \
        ca-certificates \
        cmake \
        curl \
        ffmpeg \
        mkvtoolnix \
        nasm \
        python3 \
        python3-dev \
        python3-pip \
        python3-venv \
    && rm -rf /var/lib/apt/lists/*

# Ubuntu 24.04's svt-av1 package predates the required --fgs-table and
# --enable-variance-boost flags, so build SvtAv1EncApp from pinned upstream source.
RUN set -eux; \
    curl -fsSL --retry 3 \
        "https://github.com/AOMediaCodec/SVT-AV1/archive/refs/tags/v${SVT_AV1_VERSION}.tar.gz" \
        -o /tmp/svt-av1.tar.gz; \
    echo "${SVT_AV1_SHA256}  /tmp/svt-av1.tar.gz" | sha256sum -c -; \
    mkdir -p /tmp/svt-av1-src; \
    tar -xzf /tmp/svt-av1.tar.gz -C /tmp/svt-av1-src --strip-components=1; \
    cmake -S /tmp/svt-av1-src -B /tmp/svt-av1-build \
        -DCMAKE_BUILD_TYPE=Release \
        -DBUILD_SHARED_LIBS=OFF \
        -DBUILD_TESTING=OFF \
        -DREPRODUCIBLE_BUILDS=ON \
        -DCMAKE_OUTPUT_DIRECTORY=/tmp/svt-av1-build/bin; \
    cmake --build /tmp/svt-av1-build --target SvtAv1EncApp -j"$(nproc)"; \
    install -m 0755 /tmp/svt-av1-build/bin/SvtAv1EncApp /usr/local/bin/SvtAv1EncApp; \
    test -x /usr/local/bin/SvtAv1EncApp; \
    rm -rf /tmp/svt-av1.tar.gz /tmp/svt-av1-src /tmp/svt-av1-build; \
    apt-get purge -y cmake nasm; \
    apt-get autoremove -y; \
    rm -rf /var/lib/apt/lists/*

RUN python3 -m venv /opt/venv \
    && /opt/venv/bin/pip install --no-cache-dir --upgrade pip==25.1.1

WORKDIR /app
COPY requirements.txt /tmp/requirements.txt
RUN /opt/venv/bin/pip install --no-cache-dir -r /tmp/requirements.txt \
    && rm /tmp/requirements.txt

COPY inference /app/inference
COPY models /app/models
COPY model_io /app/model_io
COPY flashvsr_plus /app/flashvsr_plus
COPY enhancia_flashvsrplus /app/enhancia_flashvsrplus
COPY operators/flashvsr_attn/pyproject.toml /app/operators/flashvsr_attn/pyproject.toml
COPY operators/flashvsr_attn/README.md /app/operators/flashvsr_attn/README.md
COPY operators/flashvsr_attn/flashvsr_attn /app/operators/flashvsr_attn/flashvsr_attn
COPY grain_presets /app/grain_presets
COPY prompt_tensor /app/prompt_tensor
COPY pyproject.toml LICENSE README.md /app/
RUN echo "${PROMPT_SHA256}  /app/prompt_tensor/posi_prompt.pth" | sha256sum -c - \
    && /opt/venv/bin/pip install --no-cache-dir --no-build-isolation --no-deps /app/operators/flashvsr_attn \
    && /opt/venv/bin/pip install --no-cache-dir --no-build-isolation --no-deps -e /app

# Bake the pinned FlashVSR+ Turbo weights; no downloads happen at runtime.
RUN set -eux; \
    mkdir -p /app/ckpts/turbo /input /output /state/cache; \
    base="https://huggingface.co/ruchangyao/FlashVSR_plus/resolve/${HF_REVISION}"; \
    curl -fsSL --retry 3 "${base}/TCDecoder.ckpt" -o /app/ckpts/TCDecoder.ckpt; \
    echo "${TCDECODER_SHA256}  /app/ckpts/TCDecoder.ckpt" | sha256sum -c -; \
    curl -fsSL --retry 3 "${base}/turbo/dit.safetensors" -o /app/ckpts/turbo/dit.safetensors; \
    echo "${TURBO_DIT_SHA256}  /app/ckpts/turbo/dit.safetensors" | sha256sum -c -; \
    curl -fsSL --retry 3 "${base}/turbo/lq_proj_in.safetensors" -o /app/ckpts/turbo/lq_proj_in.safetensors; \
    echo "${TURBO_LQ_SHA256}  /app/ckpts/turbo/lq_proj_in.safetensors" | sha256sum -c -; \
    test -x /usr/local/bin/SvtAv1EncApp; \
    test "$(command -v enhancia-flashvsrplus)" = "/opt/venv/bin/enhancia-flashvsrplus"

VOLUME ["/state"]
EXPOSE 8080

HEALTHCHECK --interval=30s --timeout=3s --start-period=10s --retries=3 \
    CMD python3 -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8080/health', timeout=2).read()"

STOPSIGNAL SIGTERM
CMD ["python3", "-m", "enhancia_flashvsrplus", "serve"]
