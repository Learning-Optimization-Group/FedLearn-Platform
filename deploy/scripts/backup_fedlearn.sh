#!/usr/bin/env bash
# =============================================================================
# FedLearn Backup Script
# =============================================================================
# Ordering invariant (consistency):
#   1. Run pg_dump FIRST while artifact-store blobs are already on disk.
#   2. Archive /var/lib/fedlearn (artifact-store, models, checkpoints, bundles)
#      AFTER pg_dump completes so every sha256 referenced by Postgres exists in
#      the tarball.
#   3. Write SHA256SUMS and manifest.json.
# =============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"

COMPOSE_FILE="$REPO_ROOT/deploy/compose/docker-compose.prod.yml"
ENV_FILE="$REPO_ROOT/deploy/compose/.env"
OUTPUT_DIR="$REPO_ROOT/backups"
DATA_DIR=""
DRY_RUN=false

usage() {
  cat <<'EOF'
Usage: backup_fedlearn.sh [OPTIONS]

Options:
  -o, --output-dir <dir>     Directory to write timestamped backup folder (default: ./backups)
  -f, --compose-file <path>  Path to docker-compose.prod.yml
  -e, --env-file <path>      Path to compose .env file
      --data-dir <dir>       Optional host path overriding container /var/lib/fedlearn tar source
      --dry-run              Print the ordered backup plan without dumping DB or creating files
  -h, --help                 Show this help text
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    -o|--output-dir)
      [[ $# -ge 2 ]] || { echo "[ERROR] $1 requires a directory" >&2; exit 2; }
      OUTPUT_DIR="$2"
      shift 2
      ;;
    -f|--compose-file)
      [[ $# -ge 2 ]] || { echo "[ERROR] $1 requires a file path" >&2; exit 2; }
      COMPOSE_FILE="$2"
      shift 2
      ;;
    -e|--env-file)
      [[ $# -ge 2 ]] || { echo "[ERROR] $1 requires a file path" >&2; exit 2; }
      ENV_FILE="$2"
      shift 2
      ;;
    --data-dir)
      [[ $# -ge 2 ]] || { echo "[ERROR] $1 requires a directory" >&2; exit 2; }
      DATA_DIR="$2"
      shift 2
      ;;
    --dry-run)
      DRY_RUN=true
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "[ERROR] Unknown argument: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

read_env_key() {
  local file="$1"
  local target_key="$2"
  local default_val="$3"
  if [[ ! -f "$file" ]]; then
    printf '%s' "$default_val"
    return
  fi
  local line k v
  while IFS= read -r line || [[ -n "$line" ]]; do
    line="${line%$'\r'}"
    [[ -z "$line" || "$line" == \#* || "$line" != *=* ]] && continue
    k="${line%%=*}"
    k="${k#export }"
    k="$(printf '%s' "$k" | tr -d '[:space:]')"
    if [[ "$k" == "$target_key" ]]; then
      v="${line#*=}"
      v="${v#"${v%%[![:space:]]*}"}"
      v="${v%"${v##*[![:space:]]}"}"
      if [[ ${#v} -ge 2 && "${v:0:1}" == '"' && "${v: -1}" == '"' ]]; then
        v="${v:1:${#v}-2}"
      elif [[ ${#v} -ge 2 && "${v:0:1}" == "'" && "${v: -1}" == "'" ]]; then
        v="${v:1:${#v}-2}"
      fi
      printf '%s' "$v"
      return
    fi
  done < "$file"
  printf '%s' "$default_val"
}

PG_DB="$(read_env_key "$ENV_FILE" "POSTGRES_DB" "federance")"
PG_USER="$(read_env_key "$ENV_FILE" "POSTGRES_USER" "federance")"
STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
BACKUP_DIR="${OUTPUT_DIR%/}/fedlearn-backup-${STAMP}"

if [[ "$DRY_RUN" == true ]]; then
  echo "=== FedLearn Backup (DRY-RUN) ==="
  echo "Compose file : $COMPOSE_FILE"
  echo "Env file     : $ENV_FILE"
  echo "Target dir   : $BACKUP_DIR"
  echo "Postgres DB  : $PG_DB (user=$PG_USER)"
  echo ""
  echo "Planned execution order (strict consistency invariant):"
  echo "  [1/3] pg_dump BEFORE artifact-store tar:"
  echo "        docker compose -f \"$COMPOSE_FILE\" --env-file \"$ENV_FILE\" exec -T postgres pg_dump -U \"$PG_USER\" -d \"$PG_DB\" --format=custom --no-owner --no-privileges > \"$BACKUP_DIR/postgres.dump\""
  echo "  [2/3] Archive artifact-store and runtime state (/var/lib/fedlearn):"
  if [[ -n "$DATA_DIR" ]]; then
    echo "        tar -C \"$DATA_DIR\" -czf \"$BACKUP_DIR/fedlearn-data.tar.gz\" ."
  else
    echo "        docker compose -f \"$COMPOSE_FILE\" --env-file \"$ENV_FILE\" exec -T backend tar -C /var/lib/fedlearn -czf - . > \"$BACKUP_DIR/fedlearn-data.tar.gz\""
  fi
  echo "  [3/3] Write SHA256SUMS and manifest.json in \"$BACKUP_DIR\""
  exit 0
fi

command -v docker >/dev/null 2>&1 || { echo "[ERROR] docker CLI not found" >&2; exit 1; }
[[ -f "$COMPOSE_FILE" ]] || { echo "[ERROR] Compose file not found: $COMPOSE_FILE" >&2; exit 1; }
[[ -f "$ENV_FILE" ]] || { echo "[ERROR] Env file not found: $ENV_FILE" >&2; exit 1; }

prev_umask="$(umask)"
umask 077
mkdir -p "$BACKUP_DIR"

cleanup_on_error() {
  local rc=$?
  umask "$prev_umask"
  if [[ $rc -ne 0 && -d "$BACKUP_DIR" ]]; then
    rm -rf "$BACKUP_DIR"
  fi
  exit $rc
}
trap cleanup_on_error EXIT

COMPOSE_ARGS=(-f "$COMPOSE_FILE" --env-file "$ENV_FILE")

echo "[1/3] Dumping PostgreSQL database ($PG_DB) BEFORE artifact-store tar..."
docker compose "${COMPOSE_ARGS[@]}" exec -T postgres \
  pg_dump -U "$PG_USER" -d "$PG_DB" --format=custom --no-owner --no-privileges \
  > "$BACKUP_DIR/postgres.dump"
[[ -s "$BACKUP_DIR/postgres.dump" ]] || { echo "[ERROR] postgres.dump is empty" >&2; exit 1; }

echo "[2/3] Archiving /var/lib/fedlearn (artifact-store, models, checkpoints, bundles)..."
if [[ -n "$DATA_DIR" ]]; then
  [[ -d "$DATA_DIR" ]] || { echo "[ERROR] --data-dir does not exist: $DATA_DIR" >&2; exit 1; }
  tar -C "$DATA_DIR" -czf "$BACKUP_DIR/fedlearn-data.tar.gz" .
else
  docker compose "${COMPOSE_ARGS[@]}" exec -T backend \
    tar -C /var/lib/fedlearn -czf - . > "$BACKUP_DIR/fedlearn-data.tar.gz"
fi
[[ -s "$BACKUP_DIR/fedlearn-data.tar.gz" ]] || { echo "[ERROR] fedlearn-data.tar.gz is empty" >&2; exit 1; }

echo "[3/3] Recording SHA256SUMS and manifest.json..."
cat > "$BACKUP_DIR/manifest.json" <<EOF
{
  "created_at_utc": "$STAMP",
  "order": ["pg_dump", "artifact_store_tar"],
  "postgres_db": "$PG_DB",
  "postgres_user": "$PG_USER",
  "files": ["postgres.dump", "fedlearn-data.tar.gz"]
}
EOF

(
  cd "$BACKUP_DIR"
  if command -v sha256sum >/dev/null 2>&1; then
    sha256sum postgres.dump fedlearn-data.tar.gz manifest.json > SHA256SUMS
  else
    shasum -a 256 postgres.dump fedlearn-data.tar.gz manifest.json > SHA256SUMS
  fi
)

trap - EXIT
umask "$prev_umask"
echo "Backup complete: $BACKUP_DIR"
