"""Manifest-driven dead-code archiver and pruner with dry-run by default."""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

ARTIFACT_SUFFIXES = frozenset({".pkl", ".png", ".pth", ".csv", ".npz"})

ARCHIVE_MANIFEST_PATHS: Tuple[str, ...] = (
    "framework/test.desc",
    "fl-runtime/architecture",
    "fl-runtime/run_clients.sh",
    "fl-runtime/benchmarks_persistent_worker.py",
    "fl-runtime/results/worker_persistence_benchmark.json",
    "framework/benchmarks/timing_profiling_benchmark.py",
    "framework/benchmarks/dp_snr_crossing.py",
    "framework/run_local_test.py",
    "framework/run_full_test_suite.py",
    "framework/run_platform_e2e_test.py",
    "framework/examples/simple_federation/run_server_debug.py",
    "scripts/test-multi-client.sh",
    "scripts/update_txt_dumps.py",
    "scripts/misc",
)

_JAVA_BASE = "backend/fl-platform-api/src/main/java/com/federated/fl_platform_api"
JAVA_AUDIT_CANDIDATES: Tuple[str, ...] = (
    f"{_JAVA_BASE}/dto/ApiResponse.java",
    f"{_JAVA_BASE}/controller/HomeController.java",
    f"{_JAVA_BASE}/controller/MyRequestsController.java",
    f"{_JAVA_BASE}/audit/CurrentOrg.java",
    f"{_JAVA_BASE}/dto/DiscoverProjectDto.java",
)


@dataclass(frozen=True)
class PruneItem:
    rel_path: str
    action: str  # "archive_delete" | "delete"
    scope: str   # "core" | "all"
    require_zero_ref: bool = False


def _path_bytes(path: Path) -> int:
    if path.is_file() or path.is_symlink():
        return path.stat().st_size
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())


def _discover_example_artifacts(repo_root: Path, covered_dirs: Iterable[Path]) -> List[PruneItem]:
    examples_dir = repo_root / "framework" / "examples"
    if not examples_dir.is_dir():
        return []
    covered = list(covered_dirs)
    found: List[PruneItem] = []
    for p in sorted(examples_dir.rglob("*")):
        if p.is_file() and p.suffix.lower() in ARTIFACT_SUFFIXES:
            rel = p.relative_to(repo_root)
            if not any(rel == par or par in rel.parents for par in covered):
                found.append(PruneItem(rel.as_posix(), action="archive_delete", scope="core"))
    return found


_LIVE_SCAN_SUFFIXES = frozenset({
    ".py", ".sh", ".java", ".yml", ".yaml", ".ts", ".tsx", ".gradle",
    ".properties", ".toml", ".json", ".mjs", ".js",
})
_SKIP_SCAN_PARTS = frozenset({
    ".git", ".venv", "node_modules", "build", "dist", "research",
    "__pycache__", ".gradle", ".pytest_cache", ".mypy_cache", ".ruff_cache",
})


def _collect_live_sources(
    repo_root: Path, manifest_paths: Iterable[str]
) -> List[Tuple[Path, str]]:
    """Read non-manifest live source, test, and CI files once with pruned directory traversal."""
    excluded = {(repo_root / p).resolve() for p in manifest_paths}
    excluded.add(Path(__file__).resolve())
    corpus: List[Tuple[Path, str]] = []
    for src in sorted(repo_root.glob("*.sh")):
        if not src.is_file():
            continue
        resolved = src.resolve()
        if any(ex == resolved or ex in resolved.parents for ex in excluded):
            continue
        corpus.append((resolved, src.read_text(encoding="utf-8", errors="ignore")))
    for root_name in (
        ".github",
        "backend",
        "frontend",
        "framework",
        "fl-runtime",
        "client-docker",
        "fedlearn-desktop",
        "mobile_client",
        "deploy",
        "scripts",
    ):
        root = repo_root / root_name
        if not root.exists():
            continue
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = [d for d in dirnames if d not in _SKIP_SCAN_PARTS]
            dp = Path(dirpath)
            for fname in filenames:
                src = dp / fname
                if src.suffix.lower() not in _LIVE_SCAN_SUFFIXES and not fname.startswith("Dockerfile"):
                    continue
                resolved = src.resolve()
                if any(ex == resolved or ex in resolved.parents for ex in excluded):
                    continue
                corpus.append((resolved, src.read_text(encoding="utf-8", errors="ignore")))
    return corpus


def _count_live_references(
    repo_root: Path, target_rel: str, corpus: List[Tuple[Path, str]]
) -> int:
    """Count references to ``target_rel`` across the preloaded live source corpus."""
    target_path = (repo_root / target_rel).resolve()
    stem = Path(target_rel).stem
    name = Path(target_rel).name
    if target_rel.endswith(".java"):
        pat = re.compile(rf"\b{re.escape(stem)}\b")
    elif target_rel.endswith(".py"):
        pat = re.compile(rf"(?:\bimport\s+{re.escape(stem)}\b|\bfrom\s+{re.escape(stem)}\b|{re.escape(name)})")
    elif target_path.is_dir():
        pat = re.compile(rf"(?:\bimport\s+{re.escape(name)}\b|\bfrom\s+{re.escape(name)}[.\s]|{re.escape(name)}/)")
    else:
        pat = re.compile(re.escape(name))
    return sum(1 for src, text in corpus if src != target_path and pat.search(text))


def build_manifest(repo_root: Path, scope: str) -> List[PruneItem]:
    items = [
        PruneItem(p, action="archive_delete", scope="core", require_zero_ref=True)
        for p in ARCHIVE_MANIFEST_PATHS
    ]
    items.extend(_discover_example_artifacts(repo_root, [Path(p) for p in ARCHIVE_MANIFEST_PATHS]))
    if scope == "all":
        items.extend(
            PruneItem(p, action="delete", scope="all", require_zero_ref=True)
            for p in JAVA_AUDIT_CANDIDATES
        )
    return items


def _delete_path(repo_root: Path, target: Path, rel_path: str, use_git: bool) -> str:
    probe = subprocess.run(
        ["git", "ls-files", "--error-unmatch", rel_path],
        cwd=repo_root,
        capture_output=True,
        check=False,
    )
    if use_git and probe.returncode == 0:
        cmd = ["git", "rm", "-q", *(["-r"] if target.is_dir() else []), rel_path]
        proc = subprocess.run(cmd, cwd=repo_root, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            raise RuntimeError(f"git rm failed for {rel_path}: {proc.stderr.strip()}")
        return "git_rm"
    shutil.rmtree(target) if target.is_dir() else target.unlink()
    return "fs_unlink"


def _archive_path(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(src, dst, dirs_exist_ok=True) if src.is_dir() else shutil.copy2(src, dst)


def run_prune(
    repo_root: Path,
    archive_root: Path,
    *,
    apply: bool = False,
    use_git: bool = False,
    scope: str = "core",
) -> Dict[str, Any]:
    archived, deleted, skipped_missing, skipped_referenced = [], [], [], []
    archived_bytes = deleted_bytes = 0
    manifest_items = build_manifest(repo_root, scope)
    corpus = _collect_live_sources(repo_root, [m.rel_path for m in manifest_items])
    for item in manifest_items:
        src = repo_root / item.rel_path
        if not src.exists():
            skipped_missing.append(item.rel_path)
            continue
        if item.require_zero_ref:
            refs = _count_live_references(repo_root, item.rel_path, corpus)
            if refs > 0:
                skipped_referenced.append({"path": item.rel_path, "references": refs})
                continue
        size = _path_bytes(src)
        deleted_bytes += size
        dst = archive_root / item.rel_path
        if item.action == "archive_delete":
            archived_bytes += size
            method = "dry_run"
            if apply:
                _archive_path(src, dst)
                method = _delete_path(repo_root, src, item.rel_path, use_git)
            archived.append({
                "path": item.rel_path, "archive": str(dst), "bytes": size, "delete_method": method
            })
        elif apply:
            _delete_path(repo_root, src, item.rel_path, use_git)
        deleted.append(item.rel_path)
    return {
        "mode": "apply" if apply else "dry_run", "scope": scope, "use_git": bool(use_git),
        "repo_root": str(repo_root), "archive_root": str(archive_root),
        "archived_bytes_reclaimed": archived_bytes, "deleted_bytes_reclaimed": deleted_bytes,
        "archived_mb_reclaimed": round(archived_bytes / (1024 * 1024), 3),
        "archived": archived, "deleted_files": deleted,
        "skipped_missing": skipped_missing, "skipped_referenced": skipped_referenced,
    }


def main(argv: Optional[List[str]] = None) -> int:
    default_repo = Path(__file__).resolve().parent.parent
    default_archive = (
        default_repo / "research" / "archive" / "legacy-platform-cleanup-2026-12-17"
    )
    ap = argparse.ArgumentParser(description="Archive and prune verified dead code safely.")
    ap.add_argument("--repo-root", type=Path, default=default_repo)
    ap.add_argument("--archive-root", type=Path, default=default_archive)
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="Preview changes without deleting.")
    mode.add_argument("--apply", action="store_true", help="Copy to archive and delete targets.")
    ap.add_argument("--git", action="store_true", help="Use git rm for tracked targets.")
    ap.add_argument("--scope", choices=["core", "all"], default="core")
    args = ap.parse_args(argv)
    summary = run_prune(
        args.repo_root.resolve(), args.archive_root.resolve(),
        apply=bool(args.apply), use_git=bool(args.git), scope=args.scope,
    )
    print(
        f"[prune_dead_code] mode={summary['mode']} scope={summary['scope']} "
        f"targets={len(summary['deleted_files'])} reclaimed={summary['archived_mb_reclaimed']} MB "
        f"missing={len(summary['skipped_missing'])} "
        f"skipped_ref={len(summary['skipped_referenced'])}"
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
