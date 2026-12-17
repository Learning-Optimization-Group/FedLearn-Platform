# =============================================================================
# FedLearn Platform API — Legacy Submodule Docker Image (JAR-only)
# =============================================================================
# NOTE: For full production deployments (including Python 3.12 FL runtime,
# fl-runtime scripts, framework package, and repo-root ../../proto resolution
# for syncContractProto), use the canonical repo-root Dockerfile instead:
#   docker build -f deploy/docker/backend-api.Dockerfile .
#
# Stage 1: build the Spring Boot jar with the project's Gradle wrapper.
# Stage 2: assemble a slim JRE runtime that runs as a non-root user.
# =============================================================================

FROM eclipse-temurin:21-jdk AS build
WORKDIR /app

# Copy Gradle wrapper and config first so dependency resolution can be cached
# independently of source changes.
COPY gradlew .
COPY gradle gradle
COPY settings.gradle build.gradle ./
RUN chmod +x gradlew && ./gradlew --no-daemon dependencies || true

COPY src src
RUN ./gradlew --no-daemon bootJar -x test

FROM eclipse-temurin:21-jre
WORKDIR /app

# Unprivileged runtime user.
ARG APP_UID=10001
ARG APP_GID=10001
RUN groupadd --system --gid ${APP_GID} fedlearn \
    && useradd --system --uid ${APP_UID} --gid ${APP_GID} --no-create-home --shell /usr/sbin/nologin fedlearn

COPY --from=build /app/build/libs/*.jar /app/
RUN jar_file="$(find /app -maxdepth 1 -name '*.jar' ! -name '*-plain.jar' | head -n 1)" \
    && test -n "$jar_file" \
    && mv "$jar_file" /app/app.jar \
    && rm -f /app/*-plain.jar

EXPOSE 8081

# Entrypoint:
#   - Normalizes postgres:// and postgresql:// DATABASE_URL (including embedded user:pass@) to JDBC form.
#   - Fails fast if required secrets or deployed-profile vars are missing.
COPY <<'EOF' /app/entrypoint.sh
#!/bin/sh
set -eu

# Percent-decode URL userinfo (RFC 3986) so passwords containing @ : / % authenticate.
urldecode() {
  printf '%s' "$1" | awk '
    BEGIN { for (i = 1; i < 256; i++) hex[sprintf("%02X", i)] = sprintf("%c", i) }
    {
      s = $0; out = ""
      while (match(s, /%[0-9A-Fa-f][0-9A-Fa-f]/)) {
        out = out substr(s, 1, RSTART - 1) hex[toupper(substr(s, RSTART + 1, 2))]
        s = substr(s, RSTART + 3)
      }
      printf "%s", out s
    }'
}

if [ -n "${DATABASE_URL:-}" ]; then
  raw_url="$DATABASE_URL"
  case "$raw_url" in
    jdbc:postgresql://*) rest="${raw_url#jdbc:postgresql://}" ;;
    postgresql://*)      rest="${raw_url#postgresql://}" ;;
    postgres://*)        rest="${raw_url#postgres://}" ;;
    *)
      echo "ERROR: Unsupported DATABASE_URL scheme (expected postgres://, postgresql://, or jdbc:postgresql://)" >&2
      exit 1
      ;;
  esac

  base="${rest%%\?*}"
  if [ "$base" != "$rest" ]; then
    query="?${rest#*\?}"
  else
    query=""
  fi
  case "$base" in
    */*)
      authority="${base%%/*}"
      path_and_query="/${base#*/}${query}"
      ;;
    *)
      authority="$base"
      path_and_query="${query}"
      ;;
  esac

  case "$authority" in
    *@*)
      userinfo="${authority%@*}"
      hostport="${authority##*@}"
      case "$userinfo" in
        *:*)
          db_user="$(urldecode "${userinfo%%:*}")"
          db_pass="$(urldecode "${userinfo#*:}")"
          ;;
        *)
          db_user="$(urldecode "$userinfo")"
          db_pass=""
          ;;
      esac
      if [ -z "${SPRING_DATASOURCE_USERNAME:-}" ] && [ -n "$db_user" ]; then
        export SPRING_DATASOURCE_USERNAME="$db_user"
      fi
      if [ -z "${SPRING_DATASOURCE_PASSWORD:-}" ] && [ -n "$db_pass" ]; then
        export SPRING_DATASOURCE_PASSWORD="$db_pass"
      fi
      ;;
    *)
      hostport="$authority"
      ;;
  esac

  if [ -z "$hostport" ]; then
    echo "ERROR: DATABASE_URL is missing host[:port]" >&2
    exit 1
  fi

  export SPRING_DATASOURCE_URL="jdbc:postgresql://${hostport}${path_and_query}"
fi

required_vars="APP_JWT_SECRET APP_INTERNAL_API_KEY SPRING_DATASOURCE_URL SPRING_DATASOURCE_USERNAME SPRING_DATASOURCE_PASSWORD"
missing=""
for v in $required_vars; do
  eval "val=\${$v:-}"
  if [ -z "$val" ]; then
    missing="$missing $v"
  fi
done

is_deployed_profile=0
profiles_csv="${SPRING_PROFILES_ACTIVE:-}"
old_ifs="$IFS"
IFS=','
for profile in $profiles_csv; do
  trimmed="$(printf '%s' "$profile" | tr -d '[:space:]')"
  case "$trimmed" in
    production|ec2demo)
      is_deployed_profile=1
      ;;
  esac
done
IFS="$old_ifs"

if [ "$is_deployed_profile" -eq 1 ]; then
  for v in CORS_ALLOWED_ORIGINS APP_FL_TOKEN_SECRET; do
    eval "val=\${$v:-}"
    if [ -z "$val" ]; then
      missing="$missing $v"
    fi
  done
fi

if [ -n "$missing" ]; then
  echo "ERROR: Required environment variables are missing:$missing" >&2
  exit 1
fi

if [ "$is_deployed_profile" -eq 1 ] && [ "${APP_JWT_SECRET}" = "${APP_FL_TOKEN_SECRET}" ]; then
  echo "ERROR: APP_FL_TOKEN_SECRET must be distinct from APP_JWT_SECRET on production/ec2demo profiles" >&2
  exit 1
fi

exec java -jar /app/app.jar "$@"
EOF
RUN chmod +x /app/entrypoint.sh \
    && chown -R fedlearn:fedlearn /app

USER fedlearn
ENTRYPOINT ["/app/entrypoint.sh"]
