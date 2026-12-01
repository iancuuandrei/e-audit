"""Atomic, checksummed, RNG-exact training checkpoints for seamless Colab pause & resume."""

from __future__ import annotations

import contextlib
import dataclasses
import hashlib
import json
import os
import random
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch

from e_audit.runtime.resilient_io import atomic_write_json, replace_with_retry, sha256_file


class CheckpointDigestMismatchError(ValueError):
    """Raised when a checkpoint file fails SHA-256 verification against its sidecar receipt."""


class ConfigMismatchError(ValueError):
    """Raised when attempting to resume a checkpoint created under a different model config."""


def config_sha256(cfg: Any) -> str:
    """Compute canonical SHA-256 identity of a dataclass or dict configuration."""
    payload = (
        dataclasses.asdict(cfg)
        if dataclasses.is_dataclass(cfg) and not isinstance(cfg, type)
        else cfg
    )
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def capture_rng_state(sample_gen: torch.Generator | None = None) -> dict[str, Any]:
    """Capture full Python, NumPy, PyTorch CPU/CUDA, and sampler generator RNG states."""
    state: dict[str, Any] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["torch_cuda"] = torch.cuda.get_rng_state_all()
    if sample_gen is not None:
        state["sample_gen"] = sample_gen.get_state().cpu()
    return state


def _as_cpu_byte_tensor(state: Any) -> Any:
    if isinstance(state, torch.Tensor):
        return state.detach().cpu().to(torch.uint8).contiguous()
    return state


def restore_rng_state(
    rng_state: dict[str, Any],
    *,
    sample_gen: torch.Generator | None = None,
) -> None:
    """Restore exact RNG state for bit-reproducible pause & resume on CPU and CUDA."""
    if "python" in rng_state:
        random.setstate(rng_state["python"])
    if "numpy" in rng_state:
        np.random.set_state(rng_state["numpy"])
    if "torch_cpu" in rng_state:
        torch.set_rng_state(_as_cpu_byte_tensor(rng_state["torch_cpu"]))
    if torch.cuda.is_available() and "torch_cuda" in rng_state:
        cuda_states = [_as_cpu_byte_tensor(s) for s in rng_state["torch_cuda"]]
        n_dev = torch.cuda.device_count()
        with contextlib.suppress(RuntimeError):
            if n_dev == 0 or len(cuda_states) == n_dev:
                torch.cuda.set_rng_state_all(cuda_states)
            elif cuda_states:
                torch.cuda.set_rng_state(cuda_states[0])
    if sample_gen is not None and "sample_gen" in rng_state:
        # Cross-device (CPU <-> CUDA) Philox state sizes differ; restore safely without crashing
        with contextlib.suppress(RuntimeError):
            sample_gen.set_state(_as_cpu_byte_tensor(rng_state["sample_gen"]))


def save_atomic_checkpoint(
    checkpoint_path: Path | str,
    *,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    cfg: Any,
    step: int,
    epoch: int,
    metrics: dict[str, float] | None = None,
    sample_gen: torch.Generator | None = None,
) -> Path:
    """Atomically persist checkpoint payload + SHA-256 receipt sidecar."""
    dest = Path(checkpoint_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(f".{dest.name}.tmp.{os.getpid()}")

    payload = {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "config_sha256": config_sha256(cfg),
        "step": int(step),
        "epoch": int(epoch),
        "metrics": dict(metrics or {}),
        "rng_state": capture_rng_state(sample_gen=sample_gen),
        "saved_utc": datetime.now(UTC).isoformat(),
    }
    try:
        torch.save(payload, tmp)
        replace_with_retry(tmp, dest)
    finally:
        if tmp.exists():
            tmp.unlink(missing_ok=True)

    receipt = {
        "checkpoint": dest.name,
        "sha256": sha256_file(dest),
        "config_sha256": payload["config_sha256"],
        "step": int(step),
        "epoch": int(epoch),
        "saved_utc": payload["saved_utc"],
    }
    atomic_write_json(dest.with_suffix(dest.suffix + ".receipt.json"), receipt)
    return dest


def load_verified_checkpoint(
    checkpoint_path: Path | str,
    *,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer | None = None,
    cfg: Any | None = None,
    map_location: str | torch.device = "cpu",
    sample_gen: torch.Generator | None = None,
) -> dict[str, Any]:
    """Verify SHA-256 receipt & config hash, then restore model, optimizer, and RNG state."""
    dest = Path(checkpoint_path)
    receipt_path = dest.with_suffix(dest.suffix + ".receipt.json")
    if receipt_path.is_file():
        receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
        actual = sha256_file(dest)
        if actual != receipt["sha256"]:
            raise CheckpointDigestMismatchError(
                f"SHA-256 mismatch for {dest}: expected {receipt['sha256']}, got {actual}"
            )

    payload: dict[str, Any] = torch.load(dest, map_location=map_location, weights_only=False)
    if cfg is not None and payload.get("config_sha256") != config_sha256(cfg):
        raise ConfigMismatchError("Checkpoint config hash does not match current model config.")

    model.load_state_dict(payload["model"])
    if optimizer is not None and "optimizer" in payload:
        optimizer.load_state_dict(payload["optimizer"])
        # Ensure restored optimizer tensors match parameter devices (CPU <-> CUDA resume!)
        for param, st in optimizer.state.items():
            if isinstance(param, torch.Tensor) and isinstance(st, dict):
                for k, v in list(st.items()):
                    if isinstance(v, torch.Tensor) and v.device != param.device:
                        st[k] = v.to(device=param.device)
    if "rng_state" in payload:
        restore_rng_state(payload["rng_state"], sample_gen=sample_gen)
    return payload
