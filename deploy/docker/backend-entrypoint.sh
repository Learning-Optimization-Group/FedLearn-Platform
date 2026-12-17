#!/bin/sh
set -eu

url_decode() {
  if command -v python3 >/dev/null 2>&1; then
    python3 -c 'import sys, urllib.parse; print(urllib.parse.unquote(sys.argv[1]), end="")' "$1"
  else
    printf '%s' "$1"
  fi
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

  case "$rest" in
    */*)
      authority="${rest%%/*}"
      path_and_query="/${rest#*/}"
      ;;
    *\?*)
      authority="${rest%%\?*}"
      path_and_query="?${rest#*\?}"
      ;;
    *)
      authority="$rest"
      path_and_query=""
      ;;
  esac

  case "$authority" in
    *@*)
      userinfo="${authority%@*}"
      hostport="${authority##*@}"
      case "$userinfo" in
        *:*)
          raw_user="${userinfo%%:*}"
          raw_pass="${userinfo#*:}"
          ;;
        *)
          raw_user="$userinfo"
          raw_pass=""
          ;;
      esac
      if [ -z "${SPRING_DATASOURCE_USERNAME:-}" ] && [ -n "$raw_user" ]; then
        export SPRING_DATASOURCE_USERNAME
        SPRING_DATASOURCE_USERNAME="$(url_decode "$raw_user")"
      fi
      if [ -z "${SPRING_DATASOURCE_PASSWORD:-}" ] && [ -n "$raw_pass" ]; then
        export SPRING_DATASOURCE_PASSWORD
        SPRING_DATASOURCE_PASSWORD="$(url_decode "$raw_pass")"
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
for var_name in $required_vars; do
  eval "var_val=\${$var_name:-}"
  if [ -z "$var_val" ]; then
    missing="$missing $var_name"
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
  for var_name in CORS_ALLOWED_ORIGINS APP_FL_TOKEN_SECRET; do
    eval "var_val=\${$var_name:-}"
    if [ -z "$var_val" ]; then
      missing="$missing $var_name"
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

# Ensure every expected subdirectory exists on mounted persistent volumes so image symlinks
# (such as /app/fl-runtime/data -> /var/lib/fedlearn/datasets) are never dangling across upgrades.
mkdir -p \
  /var/lib/fedlearn/models \
  /var/lib/fedlearn/blob-cache \
  /var/lib/fedlearn/artifact-store \
  /var/lib/fedlearn/checkpoints \
  /var/lib/fedlearn/bundles \
  /var/lib/fedlearn/tmp \
  /var/lib/fedlearn/datasets \
  /var/lib/fedlearn/data_splits

exec java -jar /app/app.jar "$@"
