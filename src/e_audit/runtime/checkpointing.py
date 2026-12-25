"""Atomic, strictly checksummed, exact-LR-schedule training checkpoints for Colab resume.

Fixes all runtime & checkpointing defects from the pre-training audits:
  1. Strict `.receipt.json` enforcement by default (`require_receipt=True`): missing receipts
     can no longer silently bypass SHA-256 verification!
  2. Persists `base_lrs`, `scheduler` state, `update_steps` (successful optimizer updates, NOT
     skipped AMP steps!), and `split_manifest_sha256` alongside `config_sha256`!
  3. Atomic `latest.prev.pt` backup-ring rotation with Drive FUSE retry safety.
"""

from __future__ import annotations

import contextlib
import dataclasses
import hashlib
import json
import os
import pickle
import random
import shutil
import uuid
import warnings
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch

from e_audit.runtime.resilient_io import atomic_write_json, replace_with_retry, sha256_file


class CheckpointDigestMismatchError(ValueError):
    """Raised when a checkpoint file fails SHA-256 or receipt verification."""


class ConfigMismatchError(ValueError):
    """Raised when attempting to resume a checkpoint created under a different config/split."""


def receipt_path_for(checkpoint_path: Path | str) -> Path:
    dest = Path(checkpoint_path)
    return dest.with_suffix(dest.suffix + ".receipt.json")


def config_sha256(cfg: Any) -> str:
    if hasattr(cfg, "model_config_dict") and callable(cfg.model_config_dict):
        payload = cfg.model_config_dict()
    elif dataclasses.is_dataclass(cfg) and not isinstance(cfg, type):
        payload = dataclasses.asdict(cfg)
    else:
        payload = cfg
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def capture_rng_state(sample_gen: torch.Generator | None = None) -> dict[str, Any]:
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
        with contextlib.suppress(RuntimeError):
            sample_gen.set_state(_as_cpu_byte_tensor(rng_state["sample_gen"]))


def _verify_receipt(dest: Path, *, require_receipt: bool = True) -> None:
    receipt_path = receipt_path_for(dest)
    if not receipt_path.is_file():
        if require_receipt:
            raise CheckpointDigestMismatchError(
                f"Missing required SHA-256 receipt sidecar for {dest}: {receipt_path}"
            )
        return
    try:
        receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise CheckpointDigestMismatchError(
            f"Corrupt or unreadable checkpoint receipt {receipt_path}: {exc}"
        ) from exc
    if not isinstance(receipt, dict):
        raise CheckpointDigestMismatchError(f"Malformed receipt {receipt_path}: expected JSON dict")
    expected_sha = receipt.get("sha256")
    if not isinstance(expected_sha, str) or not expected_sha:
        raise CheckpointDigestMismatchError(f"Malformed receipt {receipt_path}: missing sha256")
    actual = sha256_file(dest)
    if actual != expected_sha:
        raise CheckpointDigestMismatchError(
            f"SHA-256 mismatch for {dest}: expected {expected_sha}, got {actual}"
        )


def _rotate_backup_checkpoint(primary: Path, backup: Path) -> None:
    if not primary.is_file() or primary.resolve() == backup.resolve():
        return
    try:
        _verify_receipt(primary, require_receipt=True)
    except CheckpointDigestMismatchError:
        return
    backup.parent.mkdir(parents=True, exist_ok=True)
    tmp_bak = backup.with_name(f".{backup.name}.tmp.{os.getpid()}.{uuid.uuid4().hex[:8]}")
    try:
        shutil.copyfile(primary, tmp_bak)
        replace_with_retry(tmp_bak, backup)
    except OSError:
        return
    finally:
        if tmp_bak.exists():
            tmp_bak.unlink(missing_ok=True)

    primary_receipt = receipt_path_for(primary)
    backup_receipt = receipt_path_for(backup)
    if primary_receipt.is_file():
        with contextlib.suppress(OSError, UnicodeDecodeError, json.JSONDecodeError):
            rec = json.loads(primary_receipt.read_text(encoding="utf-8"))
            if isinstance(rec, dict):
                rec = dict(rec)
                rec["checkpoint"] = backup.name
                atomic_write_json(backup_receipt, rec)


def save_atomic_checkpoint(
    checkpoint_path: Path | str,
    *,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    cfg: Any,
    step: int,
    epoch: int,
    base_lrs: list[float] | None = None,
    scheduler: Any | None = None,
    update_steps: int | None = None,
    split_manifest_sha256: str = "",
    metrics: dict[str, float] | None = None,
    extra_meta: dict[str, Any] | None = None,
    sample_gen: torch.Generator | None = None,
    scaler: Any | None = None,
    backup_path: Path | str | None = None,
) -> Path:
    """Atomically persist checkpoint payload + mandatory SHA-256 receipt sidecar."""
    dest = Path(checkpoint_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if backup_path is not None:
        _rotate_backup_checkpoint(dest, Path(backup_path))

    tmp = dest.with_name(f".{dest.name}.tmp.{os.getpid()}.{uuid.uuid4().hex[:8]}")
    payload: dict[str, Any] = {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "config_sha256": config_sha256(cfg),
        "split_manifest_sha256": str(split_manifest_sha256),
        "step": int(step),
        "update_steps": int(step if update_steps is None else update_steps),
        "epoch": int(epoch),
        "base_lrs": [float(x) for x in base_lrs]
        if base_lrs is not None
        else [float(g["lr"]) for g in optimizer.param_groups],
        "metrics": dict(metrics or {}),
        "extra_meta": dict(extra_meta or {}),
        "rng_state": capture_rng_state(sample_gen=sample_gen),
        "saved_utc": datetime.now(UTC).isoformat(),
    }
    if scheduler is not None:
        payload["scheduler"] = scheduler.state_dict()
    if scaler is not None:
        payload["scaler"] = scaler.state_dict()

    try:
        with tmp.open("wb") as f:
            torch.save(payload, f)
            f.flush()
            with contextlib.suppress(OSError):
                os.fsync(f.fileno())
        replace_with_retry(tmp, dest)
    finally:
        if tmp.exists():
            tmp.unlink(missing_ok=True)

    extra_m = dict(extra_meta or {})
    receipt = {
        "checkpoint": dest.name,
        "sha256": sha256_file(dest),
        "config_sha256": payload["config_sha256"],
        "split_manifest_sha256": payload["split_manifest_sha256"],
        "step": int(step),
        "update_steps": int(payload["update_steps"]),
        "target_updates": int(extra_m.get("target_updates", payload["update_steps"])),
        "completed_target_updates": bool(extra_m.get("completed_target_updates", True)),
        "epoch": int(epoch),
        "saved_utc": payload["saved_utc"],
    }
    atomic_write_json(receipt_path_for(dest), receipt)
    return dest


def load_verified_checkpoint(
    checkpoint_path: Path | str,
    *,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer | None = None,
    scheduler: Any | None = None,
    cfg: Any | None = None,
    split_manifest_sha256: str | None = None,
    map_location: str | torch.device = "cpu",
    sample_gen: torch.Generator | None = None,
    scaler: Any | None = None,
    require_receipt: bool = True,
) -> dict[str, Any]:
    """Verify SHA-256 receipt, config & split hashes, then restore model/optimizer/scheduler/RNG."""
    dest = Path(checkpoint_path)
    if not dest.is_file():
        raise FileNotFoundError(f"Checkpoint file not found: {dest}")
    _verify_receipt(dest, require_receipt=require_receipt)

    try:
        loaded: Any = torch.load(dest, map_location=map_location, weights_only=False)
    except (EOFError, OSError, RuntimeError, pickle.UnpicklingError, ValueError) as exc:
        raise CheckpointDigestMismatchError(
            f"Corrupt or truncated checkpoint payload {dest}: {exc}"
        ) from exc

    if not isinstance(loaded, dict) or "model" not in loaded:
        raise CheckpointDigestMismatchError(f"Malformed checkpoint {dest}: missing 'model'")
    payload: dict[str, Any] = loaded

    if cfg is not None and payload.get("config_sha256") != config_sha256(cfg):
        raise ConfigMismatchError("Checkpoint config hash does not match current config.")
    if split_manifest_sha256 is not None:
        expected_split = str(split_manifest_sha256).strip()
        stored_split = str(payload.get("split_manifest_sha256", "")).strip()
        if not expected_split or not stored_split or stored_split != expected_split:
            raise ConfigMismatchError(
                "Checkpoint split manifest hash is empty or does not match current split."
            )

    model.load_state_dict(payload["model"])
    if optimizer is not None and "optimizer" in payload:
        optimizer.load_state_dict(payload["optimizer"])
        for param, st in optimizer.state.items():
            if isinstance(param, torch.Tensor) and isinstance(st, dict):
                for k, v in list(st.items()):
                    if isinstance(v, torch.Tensor) and v.device != param.device:
                        st[k] = v.to(device=param.device)
    if scheduler is not None and "scheduler" in payload:
        scheduler.load_state_dict(payload["scheduler"])
    if scaler is not None and "scaler" in payload:
        sc_state = payload["scaler"]
        # Cross-GPU BF16 -> FP16 safety: BF16 saves an empty `{}` GradScaler dict; only load when
        # the saved dict is non-empty and the target scaler is enabled!
        if (
            isinstance(sc_state, dict)
            and len(sc_state) > 0
            and (not hasattr(scaler, "is_enabled") or bool(scaler.is_enabled()))
        ):
            scaler.load_state_dict(sc_state)
    if "rng_state" in payload and isinstance(payload["rng_state"], dict):
        restore_rng_state(payload["rng_state"], sample_gen=sample_gen)
    return payload


def load_latest_verified_checkpoint(
    primary: Path | str,
    backup: Path | str | None = None,
    *,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer | None = None,
    scheduler: Any | None = None,
    cfg: Any | None = None,
    split_manifest_sha256: str | None = None,
    map_location: str | torch.device = "cpu",
    sample_gen: torch.Generator | None = None,
    scaler: Any | None = None,
    require_receipt: bool = True,
) -> dict[str, Any]:
    candidates: list[Path] = [Path(primary)]
    if backup is not None:
        bak = Path(backup)
        if bak != candidates[0]:
            candidates.append(bak)

    first_err: Exception | None = None
    for idx, cand in enumerate(candidates):
        if not cand.is_file():
            if first_err is None:
                first_err = FileNotFoundError(f"Checkpoint file not found: {cand}")
            continue
        try:
            payload = load_verified_checkpoint(
                cand,
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                cfg=cfg,
                split_manifest_sha256=split_manifest_sha256,
                map_location=map_location,
                sample_gen=sample_gen,
                scaler=scaler,
                require_receipt=require_receipt,
            )
            payload["loaded_from"] = str(cand)
            return payload
        except ConfigMismatchError:
            raise
        except (
            CheckpointDigestMismatchError,
            OSError,
            EOFError,
            RuntimeError,
            ValueError,
            KeyError,
            TypeError,
            pickle.UnpicklingError,
        ) as exc:
            if first_err is None or isinstance(first_err, FileNotFoundError):
                first_err = exc
            if idx + 1 < len(candidates):
                warnings.warn(
                    f"Primary checkpoint {cand} failed verification ({exc}); "
                    f"falling back to backup {candidates[idx + 1]}.",
                    RuntimeWarning,
                    stacklevel=2,
                )

    assert first_err is not None
    raise first_err
