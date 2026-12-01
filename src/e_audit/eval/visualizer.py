"""Forensic 2D Minimap & E-Process Visualizer for explaining flagged rounds to Valve/Riot admins."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from e_audit.physics.navmesh import NavGraph
from e_audit.runtime.resilient_io import atomic_write_json


def _sanitize_json(obj: Any) -> Any:
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else 0.0
    if isinstance(obj, (np.floating,)):
        val = float(obj)
        return val if math.isfinite(val) else 0.0
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, dict):
        return {str(k): _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v) for v in obj]
    return obj


def _safe_xy_stats(
    cf_xy: NDArray[np.float64],
) -> tuple[list[list[float]], list[list[float]]]:
    """Compute finite (T, 2) mean and std over (M, T, 2) without empty-slice/NaN warnings."""
    m_cnt, t_cnt, _ = cf_xy.shape
    if t_cnt == 0:
        return [], []
    if m_cnt == 0:
        zeros = [[0.0, 0.0] for _ in range(t_cnt)]
        return zeros, [row[:] for row in zeros]

    finite = np.isfinite(cf_xy)
    counts = np.sum(finite, axis=0)  # (T, 2)
    safe_vals = np.where(finite, cf_xy, 0.0)
    safe_counts = np.maximum(counts, 1)
    means = np.where(counts > 0, np.sum(safe_vals, axis=0) / safe_counts, 0.0)
    diffs = np.where(finite, cf_xy - means[None, :, :], 0.0)
    variances = np.where(counts > 0, np.sum(diffs * diffs, axis=0) / safe_counts, 0.0)
    stds = np.sqrt(np.maximum(variances, 0.0))
    return (
        np.round(means, 1).tolist(),
        np.round(stds, 1).tolist(),
    )


def export_forensic_round_bundle(
    out_path: str | Path,
    *,
    graph: NavGraph,
    player_xyz: NDArray[np.float32],
    true_enemy_xyz: NDArray[np.float32],
    counterfactual_xyz: NDArray[np.float32],
    round_evalue: float,
    cum_log_wealth: float,
    metadata: dict[str, Any] | None = None,
) -> Path:
    """Export compact JSON forensic bundle (64 counterfactual ghosts vs true hidden enemy)."""
    p_xyz = np.asarray(player_xyz, dtype=np.float64)
    e_xyz = np.asarray(true_enemy_xyz, dtype=np.float64)
    cf_xyz = np.asarray(counterfactual_xyz, dtype=np.float64)

    if p_xyz.ndim != 2 or p_xyz.shape[1] < 2:
        raise ValueError(f"Expected player_xyz shape (T, >=2), got {p_xyz.shape}")
    if e_xyz.ndim != 2 or e_xyz.shape[1] < 2:
        raise ValueError(f"Expected true_enemy_xyz shape (T, >=2), got {e_xyz.shape}")
    if cf_xyz.ndim != 3 or cf_xyz.shape[2] < 2:
        raise ValueError(f"Expected counterfactual_xyz shape (M, T, >=2), got {cf_xyz.shape}")

    if math.isnan(round_evalue):
        safe_e = 1.0
    elif math.isinf(round_evalue):
        safe_e = 1e12 if round_evalue > 0.0 else 0.0
    else:
        safe_e = round(max(0.0, min(float(round_evalue), 1e12)), 6)

    if math.isnan(cum_log_wealth):
        safe_lw = 0.0
    elif math.isinf(cum_log_wealth):
        safe_lw = 1e6 if cum_log_wealth > 0.0 else 0.0
    else:
        safe_lw = round(float(cum_log_wealth), 6)

    p_mean: list[float] = []
    for dim in (0, 1):
        col = p_xyz[:, dim]
        fin = col[np.isfinite(col)]
        p_mean.append(float(np.mean(fin)) if fin.size > 0 else 0.0)

    if e_xyz.shape[0] == 0:
        true_xy_list: list[list[float]] = []
    else:
        e_xy_clean = np.nan_to_num(e_xyz[:, :2], nan=0.0, posinf=0.0, neginf=0.0)
        true_xy_list = np.round(e_xy_clean, 1).tolist()

    cf_mean_list, cf_std_list = _safe_xy_stats(cf_xyz[:, :, :2])

    payload = {
        "map_name": graph.map_name,
        "num_nav_nodes": int(graph.num_nodes),
        "num_counterfactuals": int(cf_xyz.shape[0]),
        "round_evalue": safe_e,
        "cum_log_wealth": safe_lw,
        "player_xy_mean": p_mean,
        "true_enemy_xy": true_xy_list,
        "counterfactual_xy_mean": cf_mean_list,
        "counterfactual_xy_std": cf_std_list,
        "metadata": _sanitize_json(metadata) if metadata else {},
    }
    return atomic_write_json(out_path, payload)
