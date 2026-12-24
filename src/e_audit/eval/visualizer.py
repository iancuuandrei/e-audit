"""Forensic 3D/Minimap & E-Process Visualizer for explaining flagged Path A rounds."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from e_audit.physics.maps import MapContext
from e_audit.runtime.resilient_io import atomic_write_json


def _sanitize_json(obj: Any) -> Any:
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else 0.0
    if isinstance(obj, np.floating):
        val = float(obj)
        return val if math.isfinite(val) else 0.0
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, dict):
        return {str(k): _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v) for v in obj]
    return obj


def _safe_xyz_stats(
    cf_xyz: NDArray[np.float64],
) -> tuple[list[list[float]], list[list[float]]]:
    """Compute finite (T, 3) mean and std over (M, T, 3) without empty-slice/NaN warnings."""
    m_cnt, t_cnt, _ = cf_xyz.shape
    if t_cnt == 0:
        return [], []
    if m_cnt == 0:
        zeros = [[0.0, 0.0, 0.0] for _ in range(t_cnt)]
        return zeros, [row[:] for row in zeros]

    finite = np.isfinite(cf_xyz)
    counts = np.sum(finite, axis=0)
    safe_vals = np.where(finite, cf_xyz, 0.0)
    safe_counts = np.maximum(counts, 1)
    means = np.where(counts > 0, np.sum(safe_vals, axis=0) / safe_counts, 0.0)
    diffs = np.where(finite, cf_xyz - means[None, :, :], 0.0)
    variances = np.where(counts > 0, np.sum(diffs * diffs, axis=0) / safe_counts, 0.0)
    stds = np.sqrt(np.maximum(variances, 0.0))
    return (
        np.round(means, 1).tolist(),
        np.round(stds, 1).tolist(),
    )


def export_forensic_round_bundle(
    out_path: str | Path,
    *,
    map_ctx: MapContext,
    ticks: NDArray[np.int64],
    player_xyz: NDArray[np.float32],
    true_enemy_xyz: NDArray[np.float32],
    counterfactual_xyz: NDArray[np.float32],
    round_evalue: float,
    cum_log_wealth: float,
    channel_evalues: dict[str, float] | None = None,
    metadata: dict[str, Any] | None = None,
) -> Path:
    """Export compact JSON forensic bundle with ticks, 3D elevation (floors), & channel scores."""
    p_xyz = np.asarray(player_xyz, dtype=np.float64)
    e_xyz = np.asarray(true_enemy_xyz, dtype=np.float64)
    cf_xyz = np.asarray(counterfactual_xyz, dtype=np.float64)

    if p_xyz.ndim != 2 or p_xyz.shape[1] != 3:
        raise ValueError(f"Expected player_xyz shape (T, 3), got {p_xyz.shape}")
    if e_xyz.ndim != 2 or e_xyz.shape[1] != 3:
        raise ValueError(f"Expected true_enemy_xyz shape (T, 3), got {e_xyz.shape}")
    if cf_xyz.ndim != 3 or cf_xyz.shape[2] != 3:
        raise ValueError(f"Expected counterfactual_xyz shape (M, T, 3), got {cf_xyz.shape}")

    safe_e = (
        1.0
        if math.isnan(round_evalue)
        else (
            1e12
            if math.isinf(round_evalue) and round_evalue > 0
            else round(max(0.0, min(float(round_evalue), 1e12)), 6)
        )
    )
    safe_lw = (
        0.0
        if math.isnan(cum_log_wealth)
        else (
            1e6
            if math.isinf(cum_log_wealth) and cum_log_wealth > 0
            else round(float(cum_log_wealth), 6)
        )
    )

    p_traj = np.round(np.nan_to_num(p_xyz, nan=0.0, posinf=0.0, neginf=0.0), 1).tolist()
    e_traj = np.round(np.nan_to_num(e_xyz, nan=0.0, posinf=0.0, neginf=0.0), 1).tolist()
    cf_mean, cf_std = _safe_xyz_stats(cf_xyz)

    payload = {
        "map_name": map_ctx.map_name,
        "map_build": map_ctx.map_build,
        "num_nav_nodes": int(map_ctx.num_nodes),
        "num_counterfactuals": int(cf_xyz.shape[0]),
        "ticks": [int(t) for t in np.asarray(ticks, dtype=np.int64).tolist()],
        "round_evalue": safe_e,
        "cum_log_wealth": safe_lw,
        "channel_evalues": _sanitize_json(channel_evalues or {}),
        "player_xyz": p_traj,
        "true_enemy_xyz": e_traj,
        "counterfactual_xyz_mean": cf_mean,
        "counterfactual_xyz_std": cf_std,
        "metadata": _sanitize_json(metadata) if metadata else {},
    }
    return atomic_write_json(out_path, payload)
