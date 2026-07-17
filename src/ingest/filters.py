"""File discovery + filtering.

Aggressively excludes junk that pollutes retrieval: node_modules, build
artifacts, vendored/minified code, binaries, lockfiles, oversized files. For
git repos we enumerate via `git ls-files` so `.gitignore` is respected for free;
for plain directories we walk and skip known-noise dirs. Every skip is counted
and logged so ingestion reports what it dropped.
"""

from __future__ import annotations

import hashlib
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

from src.common.config import get_settings
from src.common.logging import get_logger

log = get_logger("ingest.filters")

LANGUAGE_BY_EXT: dict[str, str] = {
    ".py": "python",
    ".pyi": "python",
    ".js": "javascript",
    ".jsx": "javascript",
    ".mjs": "javascript",
    ".cjs": "javascript",
    ".ts": "typescript",
    ".tsx": "tsx",
    ".cpp": "cpp",
    ".cc": "cpp",
    ".cxx": "cpp",
    ".hpp": "cpp",
    ".hh": "cpp",
    ".h": "cpp",
    ".c": "c",
}

DOC_EXTS = {".md", ".markdown", ".rst"}

SKIP_DIRS = {
    ".git", "node_modules", "venv", ".venv", "env", ".env",
    "__pycache__", ".mypy_cache", ".ruff_cache", ".pytest_cache",
    "dist", "build", "out", "target", "bin", "obj",
    "vendor", "third_party", "third-party", "site-packages",
    ".next", ".nuxt", ".svelte-kit", "coverage", ".tox", ".idea", ".vscode",
    "__snapshots__", ".cache", ".data",
}

SKIP_SUFFIXES = (".min.js", ".min.css", ".map", ".d.ts", ".lock")
SKIP_FILENAMES = {
    "package-lock.json", "yarn.lock", "pnpm-lock.yaml", "poetry.lock",
    "Cargo.lock", "composer.lock", "Gemfile.lock",
}


@dataclass
class FileRecord:
    """A file that passed filtering, ready to parse."""

    path: str
    abs_path: str
    language: str
    size: int
    blob_hash: str
    is_doc: bool = False


@dataclass
class FilterStats:
    kept: int = 0
    skipped_dir: int = 0
    skipped_binary: int = 0
    skipped_size: int = 0
    skipped_ext: int = 0
    skipped_vendored: int = 0
    reasons: dict[str, int] = field(default_factory=dict)


def git_blob_hash(data: bytes) -> str:
    """Git's blob object id: sha1("blob <len>\\0" + data). Matches `git hash-object`,
    so unchanged files hash identically across ingests."""
    h = hashlib.sha1()
    h.update(f"blob {len(data)}\0".encode())
    h.update(data)
    return h.hexdigest()


def _looks_binary(data: bytes) -> bool:
    return b"\x00" in data[:8192]


def _is_vendored_name(name: str) -> bool:
    return name in SKIP_FILENAMES or any(name.endswith(s) for s in SKIP_SUFFIXES)


def _iter_candidate_paths(root: Path) -> list[Path]:
    """Enumerate candidate files. Prefer `git ls-files` (respects .gitignore)."""
    if (root / ".git").is_dir():
        try:
            out = subprocess.run(
                ["git", "-C", str(root), "ls-files"],
                check=True, capture_output=True, text=True,
            ).stdout
            paths = [root / line for line in out.splitlines() if line.strip()]
            if paths:
                return paths
            log.info("filters.git_ls_files_empty", root=str(root))
        except subprocess.CalledProcessError as e:
            log.warning("filters.git_ls_files_failed", error=str(e))

    results: list[Path] = []
    for p in root.rglob("*"):
        if p.is_dir():
            continue
        if any(part in SKIP_DIRS for part in p.relative_to(root).parts):
            continue
        results.append(p)
    return results


def discover(root: Path) -> tuple[list[FileRecord], FilterStats]:
    settings = get_settings()
    stats = FilterStats()
    records: list[FileRecord] = []

    for abs_path in sorted(_iter_candidate_paths(root)):
        rel = abs_path.relative_to(root).as_posix()
        parts = abs_path.relative_to(root).parts

        if any(part in SKIP_DIRS for part in parts):
            stats.skipped_dir += 1
            continue
        if _is_vendored_name(abs_path.name):
            stats.skipped_vendored += 1
            continue

        ext = abs_path.suffix.lower()
        is_doc = ext in DOC_EXTS
        language = LANGUAGE_BY_EXT.get(ext) or (
            "markdown" if ext in {".md", ".markdown"} else "rst" if ext == ".rst" else None
        )
        if language is None:
            stats.skipped_ext += 1
            continue

        try:
            size = abs_path.stat().st_size
        except OSError:
            continue
        if size > settings.max_file_bytes:
            stats.skipped_size += 1
            continue

        try:
            data = abs_path.read_bytes()
        except OSError:
            continue
        if _looks_binary(data):
            stats.skipped_binary += 1
            continue

        records.append(
            FileRecord(
                path=rel,
                abs_path=str(abs_path),
                language=language,
                size=size,
                blob_hash=git_blob_hash(data),
                is_doc=is_doc,
            )
        )
        stats.kept += 1

    records.sort(key=lambda r: r.path)
    log.info(
        "filters.discovered",
        kept=stats.kept,
        skipped_dir=stats.skipped_dir,
        skipped_binary=stats.skipped_binary,
        skipped_size=stats.skipped_size,
        skipped_ext=stats.skipped_ext,
        skipped_vendored=stats.skipped_vendored,
    )
    return records, stats
