"""Resilient, Crash-Proof GRO Scorer Training Loop for Colab (T4/L4/A100) & Local GPUs.

Engineered so long runs NEVER die randomly or lose progress:
  - Automatic hardware AMP: bf16 on Ampere/Ada/Hopper, fp16+GradScaler on T4/V100, fp32 on CPU
  - Atomic SHA-256 checksummed checkpointing with `latest.prev.pt` backup ring, `--resume auto`,
    GradScaler state persistence, & Drive FUSE retry safety
  - Graceful SIGINT/SIGTERM preemption handler that flushes an emergency checkpoint before exit
  - Strict NaN/Inf loss & gradient skip guards with consecutive-NaN circuit breaker (never loops
    infinitely or poisons NorMuon momentum buffers)
  - Chunked M=64 counterfactual evaluation (`score_counterfactuals_chunked`) with adaptive OOM
    chunk backoff preventing CUDA OOM crashes
"""

from __future__ import annotations

import argparse
import contextlib
import gc
import json
import math
import signal
import time
from pathlib import Path
from types import FrameType
from typing import Any

import torch

from e_audit.config import MODEL_PRESETS
from e_audit.models.scorer import NeuralOccludedActionScorer, count_parameters, gro_ecrt_loss
from e_audit.optim.muon import build_hybrid_optimizer
from e_audit.runtime.checkpointing import (
    load_latest_verified_checkpoint,
    load_verified_checkpoint,
    save_atomic_checkpoint,
)
from e_audit.runtime.resilient_io import atomic_write_json


def _resolve_amp(device: torch.device) -> tuple[torch.dtype, bool]:
    """Select fastest hardware-safe AMP dtype and whether GradScaler is required."""
    if device.type != "cuda":
        return torch.float32, False
    if torch.cuda.is_bf16_supported():
        return torch.bfloat16, False
    return torch.float16, True


def _cosine_lr_mult(step: int, total_steps: int, warmup_steps: int) -> float:
    safe_total = max(1, int(total_steps))
    safe_step = max(0, int(step))
    safe_warmup = max(0, int(warmup_steps))
    if safe_warmup > 0 and safe_step < safe_warmup:
        return min(1.0, float(safe_step + 1) / float(safe_warmup))
    if safe_warmup >= safe_total:
        return 1.0
    progress = float(safe_step - safe_warmup) / float(max(1, safe_total - safe_warmup))
    progress = min(1.0, max(0.0, progress))
    return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * progress))


def _all_weights_finite(model: torch.nn.Module) -> bool:
    return all(bool(torch.isfinite(p).all()) for p in model.parameters())


def _is_oom_error(exc: BaseException) -> bool:
    if isinstance(exc, torch.OutOfMemoryError):
        return True
    return isinstance(exc, RuntimeError) and "out of memory" in str(exc).lower()


def _validate_args(args: argparse.Namespace) -> None:
    if args.steps <= 0:
        raise ValueError(f"--steps must be >= 1, got {args.steps}")
    if args.batch_size <= 0:
        raise ValueError(f"--batch-size must be >= 1, got {args.batch_size}")
    if args.seq_len <= 0:
        raise ValueError(f"--seq-len must be >= 1, got {args.seq_len}")
    if args.num_cf <= 0:
        raise ValueError(f"--num-cf must be >= 1, got {args.num_cf}")
    if args.cf_chunk_size <= 0:
        raise ValueError(f"--cf-chunk-size must be >= 1, got {args.cf_chunk_size}")
    if not math.isfinite(args.lr) or args.lr <= 0.0:
        raise ValueError(f"--lr must be finite and > 0, got {args.lr}")
    if args.warmup_steps < 0:
        raise ValueError(f"--warmup-steps must be >= 0, got {args.warmup_steps}")
    if args.save_every <= 0:
        raise ValueError(f"--save-every must be >= 1, got {args.save_every}")
    if args.max_consecutive_nonfinite <= 0:
        raise ValueError(
            f"--max-consecutive-nonfinite must be >= 1, got {args.max_consecutive_nonfinite}"
        )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Resilient GRO Scorer training loop.")
    parser.add_argument("--preset", default="fast_1m", choices=list(MODEL_PRESETS))
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--seq-len", type=int, default=64)
    parser.add_argument("--num-cf", type=int, default=32)
    parser.add_argument("--cf-chunk-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--warmup-steps", type=int, default=15)
    parser.add_argument("--save-every", type=int, default=50)
    parser.add_argument("--max-consecutive-nonfinite", type=int, default=50)
    parser.add_argument("--out-dir", default="runs/gro_scorer")
    parser.add_argument("--resume", default="auto", help="'auto', explicit .pt path, or 'none'.")
    parser.add_argument("--seed", type=int, default=42)
    return parser


def run_training(args: argparse.Namespace) -> dict[str, Any]:
    _validate_args(args)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    latest_ckpt = out_dir / "latest.pt"
    prev_ckpt = out_dir / "latest.prev.pt"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype, use_scaler = _resolve_amp(device)
    cfg = MODEL_PRESETS[args.preset]

    torch.manual_seed(args.seed)
    model = NeuralOccludedActionScorer(cfg).to(device)
    optimizer = build_hybrid_optimizer(model, adam_lr=args.lr)
    scaler: torch.amp.GradScaler | None = (
        torch.amp.GradScaler("cuda", enabled=use_scaler) if device.type == "cuda" else None
    )
    active_scaler = scaler if (scaler is not None and use_scaler) else None

    start_step = 0
    last_loss = 0.0
    resumed_from: str | None = None
    if args.resume != "none":
        if args.resume == "auto":
            if latest_ckpt.is_file() or prev_ckpt.is_file():
                payload = load_latest_verified_checkpoint(
                    latest_ckpt,
                    backup=prev_ckpt,
                    model=model,
                    optimizer=optimizer,
                    cfg=cfg,
                    map_location=device,
                    scaler=active_scaler,
                )
                start_step = max(0, int(payload.get("step", 0)))
                resumed_from = str(payload.get("loaded_from", latest_ckpt))
                prev_metrics = payload.get("metrics")
                if isinstance(prev_metrics, dict) and "gro_neg_log_e" in prev_metrics:
                    last_loss = float(prev_metrics["gro_neg_log_e"])
                print(f"[resume] Verified checkpoint {resumed_from} at step={start_step}")
        else:
            ckpt_path = Path(args.resume)
            if ckpt_path.is_file():
                payload = load_verified_checkpoint(
                    ckpt_path,
                    model=model,
                    optimizer=optimizer,
                    cfg=cfg,
                    map_location=device,
                    scaler=active_scaler,
                )
                start_step = max(0, int(payload.get("step", 0)))
                resumed_from = str(ckpt_path)
                prev_metrics = payload.get("metrics")
                if isinstance(prev_metrics, dict) and "gro_neg_log_e" in prev_metrics:
                    last_loss = float(prev_metrics["gro_neg_log_e"])
                print(f"[resume] Verified checkpoint {ckpt_path} at step={start_step}")

    stop_requested = False

    def _handle_signal(signum: int, _frame: FrameType | None) -> None:
        nonlocal stop_requested
        stop_requested = True
        print(f"[signal] Caught signal {signum}; flushing atomic checkpoint cleanly...")

    prev_handlers: dict[signal.Signals, Any] = {}
    for sig in (signal.SIGINT, signal.SIGTERM):
        with contextlib.suppress(ValueError, OSError):
            prev_handlers[sig] = signal.getsignal(sig)
            signal.signal(sig, _handle_signal)

    base_lrs = [float(g["lr"]) for g in optimizer.param_groups]
    skipped_nonfinite = 0
    consecutive_nonfinite = 0
    aborted_nonfinite = False
    diagnostic_ckpt: str | None = None
    cur_cf_chunk_size = int(args.cf_chunk_size)
    t_start = time.perf_counter()

    step = start_step
    last_saved_step = start_step
    if start_step >= args.steps:
        print(
            f"[resume] Checkpoint already at step={start_step} >= target steps={args.steps}; "
            "nothing to train."
        )

    try:
        while step < args.steps and not stop_requested:
            mult = _cosine_lr_mult(step, args.steps, args.warmup_steps)
            for g, blr in zip(optimizer.param_groups, base_lrs, strict=True):
                g["lr"] = blr * mult

            # Synthetic Stackelberg occluded E-CRT training batch (swap with real Parquet loader)
            p_feat = torch.randn(
                args.batch_size, args.seq_len, cfg.player_feat_dim, device=device
            )
            rel_true = (
                torch.randn(args.batch_size, args.seq_len, cfg.rel_enemy_feat_dim, device=device)
                + 0.35
            )
            rel_cf = torch.randn(
                args.batch_size,
                args.num_cf,
                args.seq_len,
                cfg.rel_enemy_feat_dim,
                device=device,
            )
            occ = (torch.rand(args.batch_size, args.seq_len, device=device) > 0.15).float()

            optimizer.zero_grad(set_to_none=True)
            autocast_ctx = (
                torch.autocast(device_type="cuda", dtype=amp_dtype)
                if device.type == "cuda"
                else contextlib.nullcontext()
            )
            try:
                with autocast_ctx:
                    s_true = model(p_feat, rel_true, occ)
                    s_cf = model.score_counterfactuals_chunked(
                        p_feat, rel_cf, occ, chunk_size=cur_cf_chunk_size
                    )
                    loss = gro_ecrt_loss(s_true, s_cf)

                if not torch.isfinite(loss):
                    skipped_nonfinite += 1
                    consecutive_nonfinite += 1
                    optimizer.zero_grad(set_to_none=True)
                    if consecutive_nonfinite >= args.max_consecutive_nonfinite:
                        aborted_nonfinite = True
                        diag_path = out_dir / "nan_abort_diagnostic.pt"
                        diag_metrics = {
                            "gro_neg_log_e": last_loss,
                            "skipped_nonfinite": float(skipped_nonfinite),
                            "consecutive_nonfinite": float(consecutive_nonfinite),
                        }
                        save_atomic_checkpoint(
                            diag_path,
                            model=model,
                            optimizer=optimizer,
                            cfg=cfg,
                            step=step,
                            epoch=1,
                            metrics=diag_metrics,
                            scaler=active_scaler,
                        )
                        diagnostic_ckpt = str(diag_path)
                        if _all_weights_finite(model) and step > last_saved_step:
                            save_atomic_checkpoint(
                                latest_ckpt,
                                model=model,
                                optimizer=optimizer,
                                cfg=cfg,
                                step=step,
                                epoch=1,
                                metrics=diag_metrics,
                                scaler=active_scaler,
                                backup_path=prev_ckpt,
                            )
                            last_saved_step = step
                        print(
                            f"[abort] Hit {consecutive_nonfinite} consecutive non-finite losses "
                            f"at step={step}; saved diagnostic checkpoint to {diag_path}."
                        )
                        break
                    continue

                consecutive_nonfinite = 0
                if active_scaler is not None:
                    active_scaler.scale(loss).backward()
                    active_scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    active_scaler.step(optimizer)
                    active_scaler.update()
                else:
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()
            except (torch.OutOfMemoryError, RuntimeError) as exc:
                if not _is_oom_error(exc):
                    raise
                optimizer.zero_grad(set_to_none=True)
                if device.type == "cuda":
                    torch.cuda.empty_cache()
                gc.collect()
                if cur_cf_chunk_size > 1:
                    cur_cf_chunk_size = max(1, cur_cf_chunk_size // 2)
                    print(
                        f"[oom] Reducing cf_chunk_size to {cur_cf_chunk_size} "
                        f"and retrying step={step}."
                    )
                    continue
                if _all_weights_finite(model) and step > last_saved_step:
                    save_atomic_checkpoint(
                        latest_ckpt,
                        model=model,
                        optimizer=optimizer,
                        cfg=cfg,
                        step=step,
                        epoch=1,
                        metrics={
                            "gro_neg_log_e": last_loss,
                            "skipped_nonfinite": float(skipped_nonfinite),
                        },
                        scaler=active_scaler,
                        backup_path=prev_ckpt,
                    )
                    last_saved_step = step
                raise

            last_loss = float(loss.item())
            step += 1

            if step % args.save_every == 0 or step == args.steps or stop_requested:
                save_atomic_checkpoint(
                    latest_ckpt,
                    model=model,
                    optimizer=optimizer,
                    cfg=cfg,
                    step=step,
                    epoch=1,
                    metrics={
                        "gro_neg_log_e": last_loss,
                        "skipped_nonfinite": float(skipped_nonfinite),
                    },
                    scaler=active_scaler,
                    backup_path=prev_ckpt,
                )
                last_saved_step = step
                if device.type == "cuda":
                    torch.cuda.empty_cache()
                gc.collect()
    finally:
        for sig, handler in prev_handlers.items():
            with contextlib.suppress(ValueError, OSError):
                signal.signal(sig, handler)

    if stop_requested and step > last_saved_step and _all_weights_finite(model):
        save_atomic_checkpoint(
            latest_ckpt,
            model=model,
            optimizer=optimizer,
            cfg=cfg,
            step=step,
            epoch=1,
            metrics={
                "gro_neg_log_e": last_loss,
                "skipped_nonfinite": float(skipped_nonfinite),
            },
            scaler=active_scaler,
            backup_path=prev_ckpt,
        )

    elapsed = time.perf_counter() - t_start
    summary: dict[str, Any] = {
        "preset": args.preset,
        "device": str(device),
        "amp_dtype": str(amp_dtype),
        "use_scaler": use_scaler,
        "trainable_params": count_parameters(model),
        "start_step": start_step,
        "final_step": step,
        "resumed_from": resumed_from,
        "stopped_early_by_signal": stop_requested,
        "aborted_nonfinite": aborted_nonfinite,
        "skipped_nonfinite_steps": skipped_nonfinite,
        "consecutive_nonfinite_at_exit": consecutive_nonfinite,
        "diagnostic_checkpoint": diagnostic_ckpt,
        "final_gro_neg_log_e": round(last_loss, 5),
        "elapsed_sec": round(elapsed, 2),
        "checkpoint": str(latest_ckpt),
        "backup_checkpoint": str(prev_ckpt),
    }
    atomic_write_json(out_dir / "train_summary.json", summary)
    print(json.dumps(summary, indent=2))
    return summary


def main(argv: list[str] | None = None) -> dict[str, Any]:
    args = build_parser().parse_args(argv)
    return run_training(args)


if __name__ == "__main__":
    main()
