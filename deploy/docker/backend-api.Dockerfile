# syntax=docker/dockerfile:1
# =============================================================================
# FedLearn Platform API + FL Runtime — Cloud-Agnostic Production Image
# =============================================================================
# Build from the repository root so Gradle's syncContractProto task resolves
# ../../proto/fedlearn/contract/**:
#   docker build -f deploy/docker/backend-api.Dockerfile -t fedlearn-backend:latest .
# =============================================================================

FROM eclipse-temurin:21-jdk AS build
WORKDIR /workspace

# Canonical protobuf contracts (compiled at build time by syncContractProto).
COPY proto/ /workspace/proto/

WORKDIR /workspace/backend/fl-platform-api
COPY backend/fl-platform-api/gradlew backend/fl-platform-api/settings.gradle backend/fl-platform-api/build.gradle ./
COPY backend/fl-platform-api/gradle gradle
RUN chmod +x gradlew && ./gradlew --no-daemon dependencies || true

COPY backend/fl-platform-api/src src
RUN ./gradlew --no-daemon bootJar -x test \
    && jar_file="$(find build/libs -maxdepth 1 -name '*.jar' ! -name '*-plain.jar' | head -n 1)" \
    && test -n "$jar_file" \
    && cp "$jar_file" /workspace/app.jar

# -----------------------------------------------------------------------------
# Runtime stage: Java 21 JRE + Python 3.12 + CPU PyTorch + FL runtime scripts
# -----------------------------------------------------------------------------
FROM eclipse-temurin:21-jre-noble

ARG TORCH_VERSION=2.5.1
ARG TORCHVISION_VERSION=0.20.1
ARG TORCHAUDIO_VERSION=2.5.1
ARG APP_UID=10001
ARG APP_GID=10001

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

RUN apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates \
        curl \
        libgomp1 \
        python3 \
        python3-pip \
        python3-venv \
    && rm -rf /var/lib/apt/lists/*

RUN python3 -m venv /opt/venv \
    && /opt/venv/bin/pip install --no-cache-dir --upgrade pip setuptools wheel

# Install CPU-only PyTorch wheels first so requirements.txt avoids pulling CUDA packages.
RUN /opt/venv/bin/pip install --no-cache-dir \
        --index-url https://download.pytorch.org/whl/cpu \
        "torch==${TORCH_VERSION}" \
        "torchvision==${TORCHVISION_VERSION}" \
        "torchaudio==${TORCHAUDIO_VERSION}"

COPY backend/fl-platform-api/requirements.txt /tmp/backend-requirements.txt
RUN /opt/venv/bin/pip install --no-cache-dir -r /tmp/backend-requirements.txt \
    && /opt/venv/bin/pip install --no-cache-dir \
        peft \
        scikit-learn \
        PyJWT \
        "xgboost-cpu==3.4.1" \
        "byzfl==0.0.11" \
        lz4 \
    && rm -f /tmp/backend-requirements.txt

RUN groupadd --system --gid ${APP_GID} fedlearn \
    && useradd --system --uid ${APP_UID} --gid ${APP_GID} --no-create-home --shell /usr/sbin/nologin fedlearn

WORKDIR /app

COPY --from=build /workspace/app.jar /app/app.jar

COPY framework/pyproject.toml framework/setup.py framework/README.md /app/framework/
COPY framework/src/ /app/framework/src/
COPY framework/tests/fixtures/decomfl_golden/ /app/framework/tests/fixtures/decomfl_golden/
RUN /opt/venv/bin/pip install --no-cache-dir --no-deps /app/framework

COPY fl-runtime/ /app/fl-runtime/
COPY scripts/stage_model_bundle.py scripts/export_model.py /app/scripts/
COPY deploy/docker/backend-entrypoint.sh /app/backend-entrypoint.sh

RUN chmod +x /app/backend-entrypoint.sh /app/fl-runtime/*.sh \
    && mkdir -p \
        /var/lib/fedlearn/models \
        /var/lib/fedlearn/blob-cache \
        /var/lib/fedlearn/artifact-store \
        /var/lib/fedlearn/checkpoints \
        /var/lib/fedlearn/bundles \
        /var/lib/fedlearn/tmp \
        /var/lib/fedlearn/datasets \
        /var/lib/fedlearn/data_splits \
        /app/data \
    && ln -s /var/lib/fedlearn/models /app/models \
    && ln -s /var/lib/fedlearn/artifact-store /app/artifact-store \
    && ln -s /var/lib/fedlearn/checkpoints /app/data/checkpoints \
    && ln -s /var/lib/fedlearn/datasets /app/fl-runtime/data \
    && ln -s /var/lib/fedlearn/data_splits /app/fl-runtime/data_splits \
    && chown -R ${APP_UID}:${APP_GID} /var/lib/fedlearn /app/data

ENV PATH="/opt/venv/bin:${PATH}" \
    FEDLEARN_PYTHON=/opt/venv/bin/python3 \
    MODEL_BUNDLE_PYTHON=/opt/venv/bin/python3 \
    PYTHONPATH=/app/framework/src:/app/fl-runtime \
    FEDLEARN_LOG_DIR=/tmp \
    HOME=/tmp \
    TMPDIR=/var/lib/fedlearn/tmp \
    PYTHON_EXECUTABLE_PATH=/app/fl-runtime/run_init_model.sh \
    PYTHON_SCRIPT_INIT_MODEL_PATH=/app/fl-runtime/init_model.py \
    PYTHON_SCRIPT_FL_SERVER_PATH=/app/fl-runtime/run_fl_server.sh \
    PYTHON_SCRIPT_FOT_SERVER_PATH=/app/fl-runtime/run_fot_server.sh \
    PYTHON_SCRIPT_INFER_PATH=/app/fl-runtime/run_infer.sh \
    PYTHON_SCRIPT_RECIPES_PATH=/app/fl-runtime/run_recipes.sh \
    PYTHON_SCRIPT_EXECUTION_PLAN_PATH=/app/fl-runtime/run_execution_plan.sh \
    STAGE_MODEL_BUNDLE_SCRIPT=/app/scripts/stage_model_bundle.py \
    EXPORT_MODEL_SCRIPT=/app/scripts/export_model.py \
    APP_MODEL_BUNDLE_DIR=/var/lib/fedlearn/bundles \
    FEDLEARN_ARTIFACT_STORE_ROOT=/var/lib/fedlearn/artifact-store \
    APP_MODEL_BLOB_CACHE_DIR=/var/lib/fedlearn/blob-cache \
    APP_FL_CHECKPOINT_ROOT=/var/lib/fedlearn/checkpoints

EXPOSE 8081 50000-50010

HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
    CMD curl -fsS http://127.0.0.1:8081/actuator/health/readiness || exit 1

USER ${APP_UID}:${APP_GID}
ENTRYPOINT ["/app/backend-entrypoint.sh"]
