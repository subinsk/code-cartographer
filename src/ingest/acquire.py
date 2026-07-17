"""Source acquisition: local path or shallow git clone.

Public Git URLs are cloned shallowly (``--depth 1``) into the configured repos
dir; local paths are used in place. Returns the on-disk root to walk.
"""

from __future__ import annotations

import hashlib
import re
import subprocess
from pathlib import Path

from src.common.config import get_settings
from src.common.logging import get_logger

log = get_logger("ingest.acquire")

_GIT_URL = re.compile(r"^(https?://|git@|ssh://)")


def is_git_url(source: str) -> bool:
    return bool(_GIT_URL.match(source)) or source.endswith(".git")


def _repo_slug(url: str) -> str:
    name = url.rstrip("/").split("/")[-1].removesuffix(".git") or "repo"
    digest = hashlib.sha1(url.encode()).hexdigest()[:8]
    return f"{name}-{digest}"


def acquire(source: str, mode: str = "git") -> Path:
    """Return a local directory for `source`.

    mode="local": `source` is a filesystem path, used as-is.
    mode="git":   shallow-clone `source` into the repos dir (idempotent, an
                  existing clone is reused; the caller diffs by blob hash for
                  incremental re-index).
    """
    settings = get_settings()

    if mode == "local" or (mode != "git" and not is_git_url(source)):
        p = Path(source).expanduser().resolve()
        if not p.is_dir():
            raise FileNotFoundError(f"Local source path not found: {p}")
        return p

    if not is_git_url(source):
        raise ValueError(f"mode='git' but source is not a git URL: {source}")

    dest = Path(settings.repos_dir) / _repo_slug(source)
    dest.parent.mkdir(parents=True, exist_ok=True)

    if (dest / ".git").is_dir():
        log.info("acquire.reuse_clone", dest=str(dest))
        return dest

    log.info("acquire.clone", url=source, dest=str(dest))
    subprocess.run(
        ["git", "clone", "--depth", "1", source, str(dest)],
        check=True,
        capture_output=True,
        text=True,
    )
    return dest
