"""Atomic file writes, Drive-FUSE-safe syncs, SHA-256 receipts, and retry backoff."""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, TypeVar

T = TypeVar("T")


def sha256_file(path: Path | str, chunk_size: int = 1 << 20) -> str:
    """Compute hexadecimal SHA-256 digest of a file."""
    hasher = hashlib.sha256()
    with Path(path).open("rb") as f:
        while chunk := f.read(chunk_size):
            hasher.update(chunk)
    return hasher.hexdigest()


def replace_with_retry(src: Path, dst: Path, *, max_attempts: int = 4) -> None:
    """Atomically replace `dst` with `src`, surviving transient Drive FUSE / Windows locks."""
    for attempt in range(max_attempts):
        try:
            os.replace(src, dst)
            return
        except (OSError, PermissionError):
            if attempt + 1 >= max_attempts:
                raise
            time.sleep(0.2 * (2**attempt))


def atomic_write_bytes(path: Path | str, data: bytes) -> Path:
    """Write bytes to a sibling temporary file, FUSE-safe fsync, and atomically rename."""
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(f".{dest.name}.tmp.{os.getpid()}")
    try:
        with tmp.open("wb") as f:
            f.write(data)
            f.flush()
            # Google Drive FUSE occasionally raises EINVAL on fsync; suppress safely
            with contextlib.suppress(OSError):
                os.fsync(f.fileno())
        replace_with_retry(tmp, dest)
    finally:
        if tmp.exists():
            tmp.unlink(missing_ok=True)
    return dest


def atomic_write_json(path: Path | str, payload: Any) -> Path:
    """Atomically write pretty-printed canonical JSON."""
    encoded = (json.dumps(payload, indent=2, sort_keys=True) + "\n").encode("utf-8")
    return atomic_write_bytes(path, encoded)


def retry_with_backoff(
    fn: Callable[[], T],
    *,
    max_attempts: int = 4,
    base_delay_sec: float = 1.0,
) -> T:
    """Retry transient network/HF Hub/IO errors with exponential backoff."""
    last_err: Exception | None = None
    for attempt in range(max_attempts):
        try:
            return fn()
        except Exception as exc:  # noqa: BLE001
            last_err = exc
            if attempt + 1 >= max_attempts:
                raise
            time.sleep(base_delay_sec * (2**attempt))
    assert last_err is not None
    raise last_err
