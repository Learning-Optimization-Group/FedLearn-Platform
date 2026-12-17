# syntax=docker/dockerfile:1
# =============================================================================
# FedLearn Edge Client — Cloud-Agnostic Multi-Target Image (cpu / cuda)
# =============================================================================
# Build from the repository root:
#   docker build -f deploy/docker/fl-client.Dockerfile --target cpu  -t fedlearn-client:cpu .
#   docker build -f deploy/docker/fl-client.Dockerfile --target cuda -t fedlearn-client:cuda .
# =============================================================================

ARG TORCH_VERSION=2.12.0
ARG TORCHVISION_VERSION=0.27.0
ARG CUDA_BASE=nvidia/cuda:12.6.3-runtime-ubuntu24.04
ARG CUDA_INDEX=cu126
ARG APP_UID=10001
ARG APP_GID=10001

FROM python:3.12-slim-bookworm AS cpu-base
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates \
        libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && python3 -m venv /opt/venv \
    && /opt/venv/bin/pip install --no-cache-dir --upgrade pip setuptools wheel

FROM ${CUDA_BASE} AS cuda-base
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates \
        libgomp1 \
        python3 \
        python3-pip \
        python3-venv \
    && rm -rf /var/lib/apt/lists/* \
    && python3 -m venv /opt/venv \
    && /opt/venv/bin/pip install --no-cache-dir --upgrade pip setuptools wheel

# -----------------------------------------------------------------------------
# Target: cpu
# -----------------------------------------------------------------------------
FROM cpu-base AS cpu

ARG TORCH_VERSION
ARG TORCHVISION_VERSION
ARG APP_UID
ARG APP_GID

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH="/opt/venv/bin:${PATH}"

RUN /opt/venv/bin/pip install --no-cache-dir \
        --index-url https://download.pytorch.org/whl/cpu \
        "torch==${TORCH_VERSION}" \
        "torchvision==${TORCHVISION_VERSION}"

RUN groupadd --system --gid ${APP_GID} fedlearn \
    && useradd --system --uid ${APP_UID} --gid ${APP_GID} --create-home --shell /bin/bash fedlearn \
    && mkdir -p /app && chown ${APP_UID}:${APP_GID} /app /home/fedlearn

WORKDIR /app

COPY --chown=${APP_UID}:${APP_GID} framework/pyproject.toml framework/setup.py framework/README.md /app/framework/
COPY --chown=${APP_UID}:${APP_GID} framework/src/ /app/framework/src/
COPY --chown=${APP_UID}:${APP_GID} framework/tests/fixtures/decomfl_golden/ /app/framework/tests/fixtures/decomfl_golden/

RUN /opt/venv/bin/pip install --no-cache-dir \
        "/app/framework[nlp,tabular,tree,compression,vision]" \
        psutil

COPY --chown=${APP_UID}:${APP_GID} fl-runtime/ /app/fl-runtime/
COPY --chown=${APP_UID}:${APP_GID} client-docker/entrypoint.sh /app/entrypoint.sh
RUN chmod 755 /app/entrypoint.sh

ENV PYTHONPATH=/app/framework/src:/app/fl-runtime \
    HOME=/home/fedlearn \
    HF_HOME=/tmp/huggingface \
    TORCH_HOME=/tmp/torch

WORKDIR /app/fl-runtime
USER ${APP_UID}:${APP_GID}
ENTRYPOINT ["/app/entrypoint.sh"]
CMD []

# -----------------------------------------------------------------------------
# Target: cuda
# -----------------------------------------------------------------------------
FROM cuda-base AS cuda

ARG TORCH_VERSION
ARG TORCHVISION_VERSION
ARG CUDA_INDEX
ARG APP_UID
ARG APP_GID

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH="/opt/venv/bin:${PATH}"

RUN /opt/venv/bin/pip install --no-cache-dir \
        --index-url "https://download.pytorch.org/whl/${CUDA_INDEX}" \
        "torch==${TORCH_VERSION}" \
        "torchvision==${TORCHVISION_VERSION}"

RUN groupadd --system --gid ${APP_GID} fedlearn \
    && useradd --system --uid ${APP_UID} --gid ${APP_GID} --create-home --shell /bin/bash fedlearn \
    && mkdir -p /app && chown ${APP_UID}:${APP_GID} /app /home/fedlearn

WORKDIR /app

COPY --chown=${APP_UID}:${APP_GID} framework/pyproject.toml framework/setup.py framework/README.md /app/framework/
COPY --chown=${APP_UID}:${APP_GID} framework/src/ /app/framework/src/
COPY --chown=${APP_UID}:${APP_GID} framework/tests/fixtures/decomfl_golden/ /app/framework/tests/fixtures/decomfl_golden/

RUN /opt/venv/bin/pip install --no-cache-dir \
        "/app/framework[nlp,tabular,tree,compression,vision]" \
        psutil \
        nvidia-ml-py==12.575.51

COPY --chown=${APP_UID}:${APP_GID} fl-runtime/ /app/fl-runtime/
COPY --chown=${APP_UID}:${APP_GID} client-docker/entrypoint.sh /app/entrypoint.sh
RUN chmod 755 /app/entrypoint.sh

ENV PYTHONPATH=/app/framework/src:/app/fl-runtime \
    HOME=/home/fedlearn \
    HF_HOME=/tmp/huggingface \
    TORCH_HOME=/tmp/torch

WORKDIR /app/fl-runtime
USER ${APP_UID}:${APP_GID}
ENTRYPOINT ["/app/entrypoint.sh"]
CMD []
