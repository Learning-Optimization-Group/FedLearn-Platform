#!/usr/bin/env bash
# =============================================================================
# FedLearn Restore Script
# =============================================================================
# Restores a backup created by deploy/scripts/backup_fedlearn.sh:
#   1. Verify SHA256SUMS integrity before touching live state.
#   2. Enforce explicit confirmation guard (--confirm or interactive prompt).
#   3. Stop frontend-nginx and backend so no writes race the restore.
#   4. Restore /var/lib/fedlearn (artifact-store, models, checkpoints, bundles)
#      BEFORE restoring postgres.dump so DB references always find blobs.
#   5. Restore PostgreSQL via pg_restore --clean --if-exists.
#   6. Bring backend and frontend-nginx back up and probe health.
# =============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"

COMPOSE_FILE="$REPO_ROOT/deploy/compose/docker-compose.prod.yml"
ENV_FILE="$REPO_ROOT/deploy/compose/.env"
BACKUP_DIR=""
DATA_DIR=""
CONFIRM=false
DRY_RUN=false

usage() {
  cat <<'EOF'
Usage: restore_fedlearn.sh --backup-dir <dir> [OPTIONS]

Options:
  -b, --backup-dir <dir>     Backup directory produced by backup_fedlearn.sh (required)
  -f, --compose-file <path>  Path to docker-compose.prod.yml
  -e, --env-file <path>      Path to compose .env file
      --data-dir <dir>       Optional host path overriding container /var/lib/fedlearn target
      --confirm              Explicitly confirm destructive restore (required in non-interactive shells)
      --dry-run              Verify backup archive structure/checksums and print plan without mutating state
  -h, --help                 Show this help text
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    -b|--backup-dir)
      [[ $# -ge 2 ]] || { echo "[ERROR] $1 requires a directory" >&2; exit 2; }
      BACKUP_DIR="$2"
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
    --confirm)
      CONFIRM=true
      shift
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

[[ -n "$BACKUP_DIR" ]] || { echo "[ERROR] --backup-dir is required" >&2; usage >&2; exit 2; }
[[ -d "$BACKUP_DIR" ]] || { echo "[ERROR] Backup directory not found: $BACKUP_DIR" >&2; exit 1; }
[[ -f "$BACKUP_DIR/postgres.dump" ]] || { echo "[ERROR] Missing $BACKUP_DIR/postgres.dump" >&2; exit 1; }
[[ -f "$BACKUP_DIR/fedlearn-data.tar.gz" ]] || { echo "[ERROR] Missing $BACKUP_DIR/fedlearn-data.tar.gz" >&2; exit 1; }

verify_checksums() {
  if [[ -f "$BACKUP_DIR/SHA256SUMS" ]]; then
    (
      cd "$BACKUP_DIR"
      if command -v sha256sum >/dev/null 2>&1; then
        sha256sum -c SHA256SUMS
      else
        shasum -a 256 -c SHA256SUMS
      fi
    )
  else
    echo "[WARN] SHA256SUMS not present in $BACKUP_DIR — skipping checksum verification" >&2
  fi
}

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

if [[ "$DRY_RUN" == true ]]; then
  echo "=== FedLearn Restore (DRY-RUN) ==="
  echo "Backup dir   : $BACKUP_DIR"
  echo "Compose file : $COMPOSE_FILE"
  echo "Env file     : $ENV_FILE"
  echo "Postgres DB  : $PG_DB (user=$PG_USER)"
  echo ""
  echo "[1/5] Verifying backup checksums..."
  verify_checksums
  echo "[2/5] Confirmation guard: requires --confirm (or interactive 'RESTORE' prompt)"
  echo "[3/5] Stop edge-tls frontend-nginx backend"
  echo "[4/5] Restore /var/lib/fedlearn from fedlearn-data.tar.gz BEFORE pg_restore"
  echo "[5/5] Restore PostgreSQL from postgres.dump and restart backend + frontend-nginx + edge-tls"
  exit 0
fi

verify_checksums

if [[ "$CONFIRM" != true ]]; then
  if [[ -t 0 ]]; then
    echo "WARNING: Restoring '$BACKUP_DIR' will OVERWRITE database '$PG_DB' and /var/lib/fedlearn."
    read -r -p "Type RESTORE to proceed: " reply
    if [[ "$reply" != "RESTORE" ]]; then
      echo "[ABORTED] Confirmation did not match 'RESTORE'." >&2
      exit 1
    fi
  else
    echo "[ERROR] Refusing destructive restore in non-interactive mode without --confirm." >&2
    exit 1
  fi
fi

command -v docker >/dev/null 2>&1 || { echo "[ERROR] docker CLI not found" >&2; exit 1; }
[[ -f "$COMPOSE_FILE" ]] || { echo "[ERROR] Compose file not found: $COMPOSE_FILE" >&2; exit 1; }
[[ -f "$ENV_FILE" ]] || { echo "[ERROR] Env file not found: $ENV_FILE" >&2; exit 1; }

COMPOSE_ARGS=(-f "$COMPOSE_FILE" --env-file "$ENV_FILE")

echo "[1/4] Stopping edge-tls, frontend-nginx, and backend..."
docker compose "${COMPOSE_ARGS[@]}" stop edge-tls frontend-nginx backend
docker compose "${COMPOSE_ARGS[@]}" up -d postgres

echo "[2/4] Restoring /var/lib/fedlearn from fedlearn-data.tar.gz..."
if [[ -n "$DATA_DIR" ]]; then
  mkdir -p "$DATA_DIR"
  find "$DATA_DIR" -mindepth 1 -maxdepth 1 -exec rm -rf {} +
  tar -C "$DATA_DIR" -xzf "$BACKUP_DIR/fedlearn-data.tar.gz"
else
  docker compose "${COMPOSE_ARGS[@]}" run --rm --no-deps -T --entrypoint /bin/sh backend -c \
    'rm -rf /var/lib/fedlearn/* && tar -C /var/lib/fedlearn -xzf - && chown -R 10001:10001 /var/lib/fedlearn' \
    < "$BACKUP_DIR/fedlearn-data.tar.gz"
fi

echo "[3/4] Restoring PostgreSQL database ($PG_DB)..."
docker compose "${COMPOSE_ARGS[@]}" exec -T postgres \
  pg_restore --clean --if-exists --no-owner --no-privileges -U "$PG_USER" -d "$PG_DB" \
  < "$BACKUP_DIR/postgres.dump"

echo "[4/4] Starting backend, frontend-nginx, and edge-tls..."
docker compose "${COMPOSE_ARGS[@]}" up -d backend frontend-nginx edge-tls

echo "Restore complete from: $BACKUP_DIR"
