# FedLearn Backup and Restore Guide

Runbook for backing up and restoring the Docker Compose production deployment
(`deploy/compose/docker-compose.prod.yml`).

## What Is Backed Up

1. **PostgreSQL database (`postgres.dump`)** — custom-format `pg_dump` containing
   users, organizations, projects, runs, artifact registry metadata, and audit logs.
2. **Runtime artifact store (`fedlearn-data.tar.gz`)** — contents of `/var/lib/fedlearn`:
   - `artifact-store/` (content-addressed model blobs)
   - `models/` (initialized `.npz` / `.ubj` model files)
   - `blob-cache/` (materialized registry checkpoints)
   - `checkpoints/` (recoverable run checkpoints)
   - `bundles/` (on-device training bundles)

> **Not included in automated backups:** `deploy/compose/.env`, edge TLS
> certificates (`TLS_CERT_FILE` / `TLS_KEY_FILE`), and gRPC server keypairs
> (`GRPC_TLS_CERT_FILE` / `GRPC_TLS_KEY_FILE`). Store those separately in your
> secrets manager / encrypted host vault.

## Consistency Invariant: `pg_dump` Before `artifact-store` Tar

`backup_fedlearn.sh` **always executes `pg_dump` before archiving `/var/lib/fedlearn`**:

- Artifact blobs are written to `artifact-store` before Postgres commits rows that
  reference their `sha256`.
- Dumping Postgres first ensures that every `sha256` present in `postgres.dump`
  was already on disk before `fedlearn-data.tar.gz` was taken.
- Restoring runs in the reverse order: unpack `fedlearn-data.tar.gz` first, then
  `pg_restore`, then start `backend`.

## Backup Procedure

Preview the ordered plan without touching disk or containers:

```bash
./deploy/scripts/backup_fedlearn.sh --dry-run --output-dir /var/backups/fedlearn
```

Run a live backup:

```bash
./deploy/scripts/backup_fedlearn.sh \
  --compose-file deploy/compose/docker-compose.prod.yml \
  --env-file deploy/compose/.env \
  --output-dir /var/backups/fedlearn
```

Each run creates `/var/backups/fedlearn/fedlearn-backup-<UTC_TIMESTAMP>/` with
`0700` permissions containing:

- `postgres.dump`
- `fedlearn-data.tar.gz`
- `manifest.json`
- `SHA256SUMS`

## Restore Procedure

Preview and verify checksums without mutating live state:

```bash
./deploy/scripts/restore_fedlearn.sh \
  --dry-run \
  --backup-dir /var/backups/fedlearn/fedlearn-backup-<UTC_TIMESTAMP>
```

Execute the restore (requires explicit confirmation via `--confirm` or
interactive prompt):

```bash
./deploy/scripts/restore_fedlearn.sh \
  --confirm \
  --compose-file deploy/compose/docker-compose.prod.yml \
  --env-file deploy/compose/.env \
  --backup-dir /var/backups/fedlearn/fedlearn-backup-<UTC_TIMESTAMP>
```

Verify service health afterwards:

```bash
docker compose -f deploy/compose/docker-compose.prod.yml --env-file deploy/compose/.env ps
```

## Periodic Verification

- Schedule daily backups via cron or systemd timer to off-host encrypted storage.
- Regularly test `restore_fedlearn.sh` into a staging environment to confirm
  backup integrity and measure RTO.
