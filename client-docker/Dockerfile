# =============================================================================
# FedLearn Edge Client — Docker Image
# =============================================================================
# Default: standard x86_64 PyTorch image (CUDA 11.7).
# Override per target:
#   Jetson (JetPack 6 / L4T R36.x): --build-arg BASE_IMAGE=nvcr.io/nvidia/l4t-jetpack:r36.4.0
#     (or dustynv/l4t-pytorch:r36.4.0 / nvcr.io/nvidia/l4t-pytorch:r36.x tag)
#   Jetson legacy (JetPack 5 / L4T R35): --build-arg BASE_IMAGE=nvcr.io/nvidia/l4t-pytorch:r35.2.1-pth2.0-py3
#   Newer CUDA hosts: --build-arg BASE_IMAGE=pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime
# =============================================================================
ARG BASE_IMAGE=pytorch/pytorch:2.0.1-cuda11.7-cudnn8-runtime
FROM ${BASE_IMAGE}

ENV DEBIAN_FRONTEND=noninteractive PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1

RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates python3-pip \
    && rm -rf /var/lib/apt/lists/*

RUN python3 -m pip install --no-cache-dir --upgrade pip setuptools wheel

# Create the unprivileged runtime user upfront so COPY --chown sets ownership
# directly without creating a duplicate filesystem layer.
ARG APP_UID=10001
ARG APP_GID=10001
RUN groupadd --system --gid ${APP_GID} fedlearn \
    && useradd --system --uid ${APP_UID} --gid ${APP_GID} --create-home --shell /bin/bash fedlearn \
    && mkdir -p /app && chown ${APP_UID}:${APP_GID} /app /home/fedlearn

WORKDIR /app

# 1. Core framework (Single Source of Truth)
COPY --chown=${APP_UID}:${APP_GID} framework/ /app/framework/
RUN pip3 install --no-cache-dir /app/framework/

# 2. Client-specific execution scripts and requirements (layer-cached)
COPY --chown=${APP_UID}:${APP_GID} client-docker/requirements.txt .
RUN pip3 install --no-cache-dir -r requirements.txt
COPY --chown=${APP_UID}:${APP_GID} fl-runtime/ /app/fl-runtime/
COPY --chown=${APP_UID}:${APP_GID} --chmod=755 client-docker/entrypoint.sh /app/entrypoint.sh

ENV PYTHONPATH=/app:${PYTHONPATH}
WORKDIR /app/fl-runtime
USER fedlearn
ENTRYPOINT ["/app/entrypoint.sh"]
CMD []
