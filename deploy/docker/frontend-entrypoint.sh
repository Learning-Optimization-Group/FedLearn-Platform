#!/bin/sh
set -eu

json_escape() {
  printf '%s' "$1" | awk '
    BEGIN { ORS="" }
    {
      gsub(/\\/, "\\\\")
      gsub(/"/, "\\\"")
      gsub(/\r/, "\\r")
      gsub(/\t/, "\\t")
      gsub(/</, "\\u003c")
      if (NR > 1) printf "\\n"
      printf "%s", $0
    }
  '
}

ENV_JS_PATH="/tmp/env-config.js"
PROXY_CONF_PATH="/tmp/fedlearn-proxy.conf"

api_url="${FEDLEARN_PUBLIC_API_URL:-}"
server_root_url="${FEDLEARN_PUBLIC_SERVER_ROOT_URL:-}"

{
  printf 'window.__FEDLEARN_CONFIG__ = {'
  sep=""
  if [ -n "$api_url" ]; then
    escaped_api="$(json_escape "$api_url")"
    printf '%s"apiUrl":"%s"' "$sep" "$escaped_api"
    sep=","
  fi
  if [ -n "$server_root_url" ]; then
    escaped_root="$(json_escape "$server_root_url")"
    printf '%s"serverRootUrl":"%s"' "$sep" "$escaped_root"
  fi
  printf '};\n'
} > "$ENV_JS_PATH"

upstream="${BACKEND_UPSTREAM:-}"
if [ -n "$upstream" ]; then
  case "$upstream" in
    *[!A-Za-z0-9.:/_-]*|*"//"*"//"*)
      echo "ERROR: Invalid BACKEND_UPSTREAM value" >&2
      exit 1
      ;;
  esac
  case "$upstream" in
    http://*|https://*) upstream_url="$upstream" ;;
    *) upstream_url="http://${upstream}" ;;
  esac

  cat > "$PROXY_CONF_PATH" <<EOF
location /api/internal/ {
    client_max_body_size 2g;
    proxy_pass ${upstream_url};
    proxy_set_header Host              \$http_host;
    proxy_set_header X-Real-IP         \$remote_addr;
    proxy_set_header X-Forwarded-For   \$proxy_add_x_forwarded_for;
    proxy_set_header X-Forwarded-Proto \$scheme;
    proxy_read_timeout 300s;
}

location /api/ {
    proxy_pass ${upstream_url};
    proxy_set_header Host              \$http_host;
    proxy_set_header X-Real-IP         \$remote_addr;
    proxy_set_header X-Forwarded-For   \$proxy_add_x_forwarded_for;
    proxy_set_header X-Forwarded-Proto \$scheme;
    proxy_read_timeout 120s;
}

location /actuator/health {
    proxy_pass ${upstream_url};
    proxy_set_header Host              \$http_host;
    proxy_set_header X-Real-IP         \$remote_addr;
    proxy_set_header X-Forwarded-For   \$proxy_add_x_forwarded_for;
    proxy_set_header X-Forwarded-Proto \$scheme;
    proxy_read_timeout 30s;
}

location /ws-logs {
    proxy_pass ${upstream_url};
    proxy_http_version 1.1;
    proxy_set_header Upgrade           \$http_upgrade;
    proxy_set_header Connection        \$connection_upgrade;
    proxy_set_header Host              \$http_host;
    proxy_set_header X-Real-IP         \$remote_addr;
    proxy_set_header X-Forwarded-For   \$proxy_add_x_forwarded_for;
    proxy_set_header X-Forwarded-Proto \$scheme;
    proxy_read_timeout 3600s;
    proxy_send_timeout 3600s;
}
EOF
else
  : > "$PROXY_CONF_PATH"
fi

exec nginx -g 'daemon off;'
