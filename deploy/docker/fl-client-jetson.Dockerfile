# syntax=docker/dockerfile:1
# =============================================================================
# FedLearn Edge Client — NVIDIA Jetson ARM64 (JetPack 6 / L4T R36.x)
# =============================================================================
# Build from the repository root (linux/arm64):
#   docker build --platform linux/arm64 -f deploy/docker/fl-client-jetson.Dockerfile -t fedlearn-client:jetson .
# =============================================================================

ARG BASE_IMAGE=dustynv/l4t-pytorch:r36.4.0
FROM ${BASE_IMAGE}

ARG APP_UID=10001
ARG APP_GID=10001

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

RUN apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates \
        libgomp1 \
        python3-pip \
    && rm -rf /var/lib/apt/lists/*

RUN groupadd --system --gid ${APP_GID} fedlearn \
    && useradd --system --uid ${APP_UID} --gid ${APP_GID} --create-home --shell /bin/bash fedlearn \
    && mkdir -p /app && chown ${APP_UID}:${APP_GID} /app /home/fedlearn

WORKDIR /app

COPY --chown=${APP_UID}:${APP_GID} framework/pyproject.toml framework/setup.py framework/README.md /app/framework/
COPY --chown=${APP_UID}:${APP_GID} framework/src/ /app/framework/src/
COPY --chown=${APP_UID}:${APP_GID} framework/tests/fixtures/decomfl_golden/ /app/framework/tests/fixtures/decomfl_golden/
COPY client-docker/requirements.txt /tmp/client-requirements.txt

# Preserve pre-installed L4T torch/torchvision wheels by stripping torch* lines
# and installing framework + runtime libraries with --no-deps.
RUN grep -Ev '^(torch|torchvision|torchaudio)([=<>!~\[ ]|$)' /tmp/client-requirements.txt > /tmp/jetson-requirements.txt \
    && pip3 install --no-cache-dir --no-deps -r /tmp/jetson-requirements.txt \
    && pip3 install --no-cache-dir --no-deps \
        "PyJWT>=2.8,<3" \
        "cryptography>=50.0.1,<51.0" \
        "cffi>=2.0.0" \
        pycparser \
        "peft>=0.11" \
        "pydantic>=2.5,<3.0" \
        pydantic_core \
        annotated-types \
        "msgpack>=1.0,<2.0" \
        "xxhash>=3.0,<4.0" \
        pyarrow \
        "xgboost-cpu==3.4.1" \
        "byzfl==0.0.11" \
        "timm>=1.0.29" \
        aiohappyeyeballs \
        aiosignal \
        attrs \
        frozenlist \
        multidict \
        propcache \
        yarl \
    && pip3 install --no-cache-dir --no-deps /app/framework \
    && rm -f /tmp/client-requirements.txt /tmp/jetson-requirements.txt

COPY --chown=${APP_UID}:${APP_GID} fl-runtime/ /app/fl-runtime/
COPY --chown=${APP_UID}:${APP_GID} --chmod=755 client-docker/entrypoint.sh /app/entrypoint.sh

ENV PYTHONPATH=/app/framework/src:/app/fl-runtime \
    HOME=/home/fedlearn \
    HF_HOME=/tmp/huggingface \
    TORCH_HOME=/tmp/torch

WORKDIR /app/fl-runtime
USER ${APP_UID}:${APP_GID}
ENTRYPOINT ["/app/entrypoint.sh"]
CMD []
