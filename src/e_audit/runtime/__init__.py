"""Resilient Colab I/O and atomic checkpointing utilities."""

from e_audit.runtime.checkpointing import (
    CheckpointDigestMismatchError,
    ConfigMismatchError,
    capture_rng_state,
    config_sha256,
    load_latest_verified_checkpoint,
    load_verified_checkpoint,
    receipt_path_for,
    restore_rng_state,
    save_atomic_checkpoint,
)
from e_audit.runtime.resilient_io import (
    atomic_write_bytes,
    atomic_write_json,
    replace_with_retry,
    retry_with_backoff,
    sha256_file,
)

__all__ = [
    "CheckpointDigestMismatchError",
    "ConfigMismatchError",
    "atomic_write_bytes",
    "atomic_write_json",
    "capture_rng_state",
    "config_sha256",
    "load_latest_verified_checkpoint",
    "load_verified_checkpoint",
    "receipt_path_for",
    "replace_with_retry",
    "restore_rng_state",
    "retry_with_backoff",
    "save_atomic_checkpoint",
    "sha256_file",
]
