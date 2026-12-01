"""Resilient Colab I/O and atomic checkpointing utilities."""

from e_audit.runtime.checkpointing import (
    CheckpointDigestMismatchError,
    ConfigMismatchError,
    capture_rng_state,
    config_sha256,
    load_verified_checkpoint,
    restore_rng_state,
    save_atomic_checkpoint,
)
from e_audit.runtime.resilient_io import atomic_write_bytes, atomic_write_json, sha256_file

__all__ = [
    "CheckpointDigestMismatchError",
    "ConfigMismatchError",
    "atomic_write_bytes",
    "atomic_write_json",
    "capture_rng_state",
    "config_sha256",
    "load_verified_checkpoint",
    "restore_rng_state",
    "save_atomic_checkpoint",
    "sha256_file",
]
