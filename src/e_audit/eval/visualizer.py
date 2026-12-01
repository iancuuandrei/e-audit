"""Forensic 2D Minimap & E-Process Visualizer for explaining flagged rounds to Valve/Riot admins."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from e_audit.physics.navmesh import NavGraph
from e_audit.runtime.resilient_io import atomic_write_json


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
    payload = {
        "map_name": graph.map_name,
        "num_nav_nodes": graph.num_nodes,
        "num_counterfactuals": int(counterfactual_xyz.shape[0]),
        "round_evalue": round(float(round_evalue), 6),
        "cum_log_wealth": round(float(cum_log_wealth), 6),
        "player_xy_mean": [float(player_xyz[:, 0].mean()), float(player_xyz[:, 1].mean())],
        "true_enemy_xy": np.round(true_enemy_xyz[:, :2], 1).tolist(),
        "counterfactual_xy_mean": np.round(counterfactual_xyz.mean(axis=0)[:, :2], 1).tolist(),
        "counterfactual_xy_std": np.round(counterfactual_xyz.std(axis=0)[:, :2], 1).tolist(),
        "metadata": metadata or {},
    }
    return atomic_write_json(out_path, payload)
