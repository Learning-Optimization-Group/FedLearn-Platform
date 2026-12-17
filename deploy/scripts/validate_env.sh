#!/usr/bin/env bash
# =============================================================================
# FedLearn Production Environment Validator (fail-closed)
# =============================================================================
# Safely parses a dotenv file WITHOUT eval/source and verifies:
#   - Required variables are present and non-placeholder
#   - APP_JWT_SECRET and APP_FL_TOKEN_SECRET are single-line Base64 >= 32 bytes
#   - APP_JWT_SECRET != APP_FL_TOKEN_SECRET
#   - CORS_ALLOWED_ORIGINS contains explicit https:// origins (no wildcards)
#   - ECS_CLUSTER_NAME is blank
#   - TLS_CERT_FILE, TLS_KEY_FILE, GRPC_TLS_CERT_FILE, GRPC_TLS_KEY_FILE exist
#     and are non-empty (unless --skip-cert-files is passed)
# =============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
ENV_FILE="$REPO_ROOT/deploy/compose/.env"
SKIP_CERT_FILES=false
ERRORS=0

usage() {
  cat <<'EOF'
Usage: validate_env.sh [OPTIONS] [path/to/.env]

Options:
  --env-file <path>   Path to dotenv file (default: deploy/compose/.env)
  --skip-cert-files   Skip existence/non-empty checks on TLS/gRPC cert files
  -h, --help          Show this help text
EOF
}

POSITIONAL_SET=false
while [[ $# -gt 0 ]]; do
  case "$1" in
    --env-file)
      [[ $# -ge 2 ]] || { echo "[ERROR] --env-file requires a path" >&2; exit 2; }
      ENV_FILE="$2"
      POSITIONAL_SET=true
      shift 2
      ;;
    --skip-cert-files)
      SKIP_CERT_FILES=true
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    -*)
      echo "[ERROR] Unknown option: $1" >&2
      usage >&2
      exit 2
      ;;
    *)
      if [[ "$POSITIONAL_SET" == true ]]; then
        echo "[ERROR] Unexpected extra positional argument: $1" >&2
        exit 2
      fi
      ENV_FILE="$1"
      POSITIONAL_SET=true
      shift
      ;;
  esac
done

fail() {
  printf '[FAIL] %s\n' "$1" >&2
  ERRORS=$((ERRORS + 1))
}

pass() {
  printf '[PASS] %s\n' "$1"
}

if [[ ! -f "$ENV_FILE" ]]; then
  echo "[ERROR] Env file not found: $ENV_FILE" >&2
  exit 1
fi

trim() {
  local s="$1"
  s="${s#"${s%%[![:space:]]*}"}"
  s="${s%"${s##*[![:space:]]}"}"
  printf '%s' "$s"
}

set_parsed_var() {
  local key="$1"
  local val="$2"
  printf -v "ENV_${key}" '%s' "$val"
}

get_parsed_var() {
  local key="$1"
  local var_name="ENV_${key}"
  printf '%s' "${!var_name:-}"
}

has_parsed_var() {
  local key="$1"
  local var_name="ENV_${key}"
  [[ -n "${!var_name+x}" ]]
}

# Safe line-by-line dotenv parser (never uses eval or source).
line_num=0
while IFS= read -r raw_line || [[ -n "$raw_line" ]]; do
  line_num=$((line_num + 1))
  raw_line="${raw_line%$'\r'}"
  trimmed="$(trim "$raw_line")"
  [[ -z "$trimmed" || "$trimmed" == \#* ]] && continue

  if [[ "$trimmed" == export\ * ]]; then
    trimmed="$(trim "${trimmed#export }")"
  fi

  if [[ "$trimmed" != *=* ]]; then
    fail "Line $line_num: malformed dotenv entry (missing '=')"
    continue
  fi

  key="$(trim "${trimmed%%=*}")"
  val="$(trim "${trimmed#*=}")"

  if ! [[ "$key" =~ ^[A-Za-z_][A-Za-z0-9_]*$ ]]; then
    fail "Line $line_num: invalid variable name '$key'"
    continue
  fi

  if [[ ${#val} -ge 2 && "${val:0:1}" == '"' && "${val: -1}" == '"' ]]; then
    val="${val:1:${#val}-2}"
  elif [[ ${#val} -ge 2 && "${val:0:1}" == "'" && "${val: -1}" == "'" ]]; then
    val="${val:1:${#val}-2}"
  else
    # Strip trailing inline comment on unquoted values only when preceded by whitespace.
    if [[ "$val" =~ ^(.*[^[:space:]])[[:space:]]+#.*$ ]]; then
      val="$(trim "${BASH_REMATCH[1]}")"
    elif [[ "$val" == \#* ]]; then
      val=""
    fi
    if [[ "$val" == *'$('* || "$val" == *'`'* ]]; then
      fail "Line $line_num ($key): unquoted command substitution syntax is forbidden"
      continue
    fi
  fi

  set_parsed_var "$key" "$val"
done < "$ENV_FILE"

is_placeholder() {
  local val="$1"
  local lower
  lower="$(printf '%s' "$val" | tr '[:upper:]' '[:lower:]')"
  case "$lower" in
    *replace_with*|*change_me*|*placeholder*|*generate_a_secure*|*dev-only*|*duckdns.org*|*example.com*|*example.org*|*example.net*|*example.edu*|*your-*)
      return 0
      ;;
  esac
  return 1
}

decode_base64_byte_len() {
  local b64="$1"
  if ! [[ "$b64" =~ ^[A-Za-z0-9+/]+={0,2}$ ]] || (( ${#b64} % 4 != 0 )); then
    return 1
  fi
  local bytes
  if command -v openssl >/dev/null 2>&1; then
    bytes="$(printf '%s' "$b64" | openssl base64 -d -A 2>/dev/null | wc -c | tr -d '[:space:]')" || return 1
  elif command -v python3 >/dev/null 2>&1; then
    bytes="$(python3 -c 'import base64, sys; print(len(base64.b64decode(sys.argv[1], validate=True)))' "$b64" 2>/dev/null)" || return 1
  else
    bytes="$(printf '%s' "$b64" | base64 -d 2>/dev/null | wc -c | tr -d '[:space:]')" || return 1
  fi
  [[ "$bytes" =~ ^[0-9]+$ ]] || return 1
  printf '%s' "$bytes"
}

required_keys=(
  FEDLEARN_DOMAIN
  POSTGRES_DB
  POSTGRES_USER
  POSTGRES_PASSWORD
  APP_JWT_SECRET
  APP_FL_TOKEN_SECRET
  APP_INTERNAL_API_KEY
  CORS_ALLOWED_ORIGINS
)

for k in "${required_keys[@]}"; do
  v="$(get_parsed_var "$k")"
  if [[ -z "$v" ]]; then
    fail "$k is missing or empty"
  elif is_placeholder "$v"; then
    fail "$k still contains a placeholder or example domain/host"
  else
    pass "$k is present and non-placeholder"
  fi
done

pg_pass="$(get_parsed_var POSTGRES_PASSWORD)"
if [[ -n "$pg_pass" ]]; then
  case "$(printf '%s' "$pg_pass" | tr '[:upper:]' '[:lower:]')" in
    federance|postgres|password|admin|secret)
      fail "POSTGRES_PASSWORD uses a weak default value"
      ;;
  esac
fi

for secret_key in APP_JWT_SECRET APP_FL_TOKEN_SECRET; do
  sval="$(get_parsed_var "$secret_key")"
  if [[ -n "$sval" ]]; then
    if byte_len="$(decode_base64_byte_len "$sval")"; then
      if (( byte_len < 32 )); then
        fail "$secret_key decodes to $byte_len bytes (must be >= 32 bytes)"
      else
        pass "$secret_key is valid Base64 ($byte_len bytes >= 32)"
      fi
    else
      fail "$secret_key is not valid single-line standard Base64"
    fi
  fi
done

jwt_secret="$(get_parsed_var APP_JWT_SECRET)"
fl_secret="$(get_parsed_var APP_FL_TOKEN_SECRET)"
if [[ -n "$jwt_secret" && -n "$fl_secret" ]]; then
  if [[ "$jwt_secret" == "$fl_secret" ]]; then
    fail "APP_FL_TOKEN_SECRET must be distinct from APP_JWT_SECRET"
  else
    pass "APP_JWT_SECRET and APP_FL_TOKEN_SECRET are distinct"
  fi
fi

internal_key="$(get_parsed_var APP_INTERNAL_API_KEY)"
if [[ -n "$internal_key" && ${#internal_key} -lt 32 ]]; then
  fail "APP_INTERNAL_API_KEY must be at least 32 characters (got ${#internal_key})"
fi

cors_csv="$(get_parsed_var CORS_ALLOWED_ORIGINS)"
if [[ -n "$cors_csv" ]]; then
  cors_ok=true
  IFS=',' read -ra origins <<< "$cors_csv"
  for raw_origin in "${origins[@]}"; do
    origin="$(trim "$raw_origin")"
    if [[ -z "$origin" ]]; then
      fail "CORS_ALLOWED_ORIGINS contains an empty origin entry"
      cors_ok=false
    elif [[ "$origin" == *"*"* ]]; then
      fail "CORS_ALLOWED_ORIGINS must not contain wildcards ($origin)"
      cors_ok=false
    elif [[ "$origin" != https://* ]]; then
      fail "CORS_ALLOWED_ORIGINS entry must use https:// ($origin)"
      cors_ok=false
    elif [[ "$origin" == */ ]]; then
      fail "CORS_ALLOWED_ORIGINS entry must not have a trailing slash ($origin)"
      cors_ok=false
    elif is_placeholder "$origin"; then
      fail "CORS_ALLOWED_ORIGINS contains a placeholder or example domain ($origin)"
      cors_ok=false
    fi
  done
  if [[ "$cors_ok" == true ]]; then
    pass "CORS_ALLOWED_ORIGINS uses explicit https:// origins"
  fi
fi

ecs_cluster="$(get_parsed_var ECS_CLUSTER_NAME)"
if [[ -n "$ecs_cluster" ]]; then
  fail "ECS_CLUSTER_NAME must be blank (single-host orchestration is enforced at boot)"
else
  pass "ECS_CLUSTER_NAME is blank"
fi

if [[ "$SKIP_CERT_FILES" == false ]]; then
  for cert_var in TLS_CERT_FILE TLS_KEY_FILE GRPC_TLS_CERT_FILE GRPC_TLS_KEY_FILE; do
    cpath="$(get_parsed_var "$cert_var")"
    if [[ -z "$cpath" ]]; then
      fail "$cert_var is missing or empty (pass --skip-cert-files for dry-run without cert files)"
    elif [[ ! -f "$cpath" || ! -s "$cpath" ]]; then
      fail "$cert_var file missing or empty: $cpath"
    else
      pass "$cert_var exists and is non-empty ($cpath)"
    fi
  done
else
  pass "Certificate file checks skipped (--skip-cert-files)"
fi

if (( ERRORS > 0 )); then
  printf '\nValidation FAILED with %d error(s).\n' "$ERRORS" >&2
  exit 1
fi

printf '\nValidation PASSED (%s).\n' "$ENV_FILE"
