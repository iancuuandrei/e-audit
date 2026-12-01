"""Atomic file writes, Drive-FUSE-safe syncs, SHA-256 receipts, and retry backoff."""

from __future__ import annotations

import contextlib
import hashlib
import json
import math
import os
import random
import time
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Any, TypeVar

T = TypeVar("T")


def sha256_file(path: Path | str, chunk_size: int = 1 << 20) -> str:
    """Compute hexadecimal SHA-256 digest of a file."""
    size = max(1, int(chunk_size))
    hasher = hashlib.sha256()
    with Path(path).open("rb") as f:
        while chunk := f.read(size):
            hasher.update(chunk)
    return hasher.hexdigest()


def replace_with_retry(src: Path, dst: Path, *, max_attempts: int = 4) -> None:
    """Atomically replace `dst` with `src`, surviving transient Drive FUSE / Windows locks."""
    attempts = max(1, int(max_attempts))
    for attempt in range(attempts):
        try:
            os.replace(src, dst)
            return
        except (OSError, PermissionError):
            if attempt + 1 >= attempts:
                raise
            delay = 0.2 * (2**attempt) * random.uniform(0.8, 1.2)
            time.sleep(delay)


def atomic_write_bytes(path: Path | str, data: bytes) -> Path:
    """Write bytes to a sibling temporary file, FUSE-safe fsync, and atomically rename."""
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(f".{dest.name}.tmp.{os.getpid()}.{uuid.uuid4().hex[:8]}")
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
    jitter: float = 0.25,
    max_delay_sec: float | None = None,
    retry_exceptions: tuple[type[Exception], ...] = (Exception,),
) -> T:
    """Retry transient network/HF Hub/IO errors with exponential backoff and jitter.

    Never catches `KeyboardInterrupt` or `SystemExit`.
    """
    attempts = max(1, int(max_attempts))
    base_delay = (
        max(0.0, float(base_delay_sec))
        if math.isfinite(base_delay_sec)
        else 1.0
    )
    jitter_frac = (
        min(1.0, max(0.0, float(jitter)))
        if math.isfinite(jitter)
        else 0.0
    )

    last_err: Exception | None = None
    for attempt in range(attempts):
        try:
            return fn()
        except (KeyboardInterrupt, SystemExit):
            raise
        except retry_exceptions as exc:
            last_err = exc
            if attempt + 1 >= attempts:
                raise
            delay = base_delay * (2**attempt)
            if jitter_frac > 0.0 and delay > 0.0:
                delay *= 1.0 + random.uniform(-jitter_frac, jitter_frac)
            if max_delay_sec is not None and math.isfinite(max_delay_sec):
                delay = min(delay, max(0.0, float(max_delay_sec)))
            if delay > 0.0:
                time.sleep(delay)
    assert last_err is not None
    raise last_err
