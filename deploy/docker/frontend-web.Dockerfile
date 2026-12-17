# syntax=docker/dockerfile:1
# =============================================================================
# FedLearn Frontend Web SPA — Cloud-Agnostic Production Image
# =============================================================================
# Build from the repository root:
#   docker build -f deploy/docker/frontend-web.Dockerfile -t fedlearn-frontend:latest .
# =============================================================================

FROM node:24-slim AS build
WORKDIR /app

COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci

COPY frontend/ ./

ARG VITE_FEDLEARN_API_URL=/api
ARG VITE_SERVER_ROOT_URL=__SAME_ORIGIN__
ENV VITE_FEDLEARN_API_URL=${VITE_FEDLEARN_API_URL} \
    VITE_SERVER_ROOT_URL=${VITE_SERVER_ROOT_URL}

RUN npm run build

# -----------------------------------------------------------------------------
# Runtime stage: unprivileged nginx listening on :8080 (UID 101)
# -----------------------------------------------------------------------------
FROM nginxinc/nginx-unprivileged:1.27-alpine-slim

COPY --from=build /app/dist /usr/share/nginx/html
COPY deploy/docker/nginx/frontend.conf /etc/nginx/conf.d/default.conf
COPY --chmod=755 deploy/docker/frontend-entrypoint.sh /usr/local/bin/frontend-entrypoint.sh

EXPOSE 8080

USER 101

HEALTHCHECK --interval=30s --timeout=3s --start-period=5s --retries=3 \
    CMD wget -q -O /dev/null http://127.0.0.1:8080/healthz || exit 1

ENTRYPOINT ["/usr/local/bin/frontend-entrypoint.sh"]
