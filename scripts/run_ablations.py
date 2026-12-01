"""Ablation runner over configs/ablation_matrix.yaml for Server-Native E-AUDIT."""

from __future__ import annotations

import argparse
import dataclasses
import json
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from e_audit.config import MODEL_PRESETS, EAuditConfig
from e_audit.data.loaders import build_synthetic_corridor_arena, simulate_round_on_navgraph
from e_audit.eval.pipeline import audit_player_round_ecrt
from e_audit.runtime.resilient_io import atomic_write_json


def _apply_overrides(cfg: EAuditConfig, overrides: dict[str, Any]) -> EAuditConfig:
    valid = {f.name for f in dataclasses.fields(EAuditConfig)}
    return dataclasses.replace(cfg, **{k: v for k, v in overrides.items() if k in valid})


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Server-Native E-AUDIT ablation matrix.")
    parser.add_argument("--matrix", default="configs/ablation_matrix.yaml")
    parser.add_argument("--rounds", type=int, default=8)
    parser.add_argument("--out", default="results/ablation_summary.json")
    args = parser.parse_args()
    if args.rounds <= 0:
        raise ValueError(f"--rounds must be >= 1, got {args.rounds}")

    matrix_path = Path(args.matrix)
    if not matrix_path.is_file():
        raise FileNotFoundError(f"Ablation matrix not found: {matrix_path}")
    spec = yaml.safe_load(matrix_path.read_text(encoding="utf-8"))
    if not isinstance(spec, dict) or not isinstance(spec.get("ablations"), list):
        raise ValueError(f"Malformed ablation matrix YAML in {matrix_path}")
    preset_name = str(spec.get("base_preset", "fast_1m"))
    if preset_name not in MODEL_PRESETS:
        raise ValueError(
            f"Unknown base_preset {preset_name!r}; expected one of {sorted(MODEL_PRESETS)}"
        )
    base_cfg = MODEL_PRESETS[preset_name]
    graph = build_synthetic_corridor_arena()
    base_pot = np.zeros((24, graph.num_nodes), dtype=np.float64)
    base_pot[:, graph.coords[:, 0] <= 100.0] = 8.0

    rows: list[dict[str, Any]] = []
    for entry in spec["ablations"]:
        cfg = _apply_overrides(base_cfg, entry.get("overrides") or {})
        clean_e: list[float] = []
        esp_e: list[float] = []
        for r in range(args.rounds):
            rnd_c, _ = simulate_round_on_navgraph(graph, steps=24, esp_strength=0.0, seed=10 + r)
            res_c = audit_player_round_ecrt(
                rnd_c, graph, cfg, player_slot=0, target_enemy_slot=5, potentials=base_pot, seed=r
            )
            clean_e.append(res_c.round_evalue)

            rnd_h, _ = simulate_round_on_navgraph(graph, steps=24, esp_strength=0.7, seed=110 + r)
            res_h = audit_player_round_ecrt(
                rnd_h,
                graph,
                cfg,
                player_slot=0,
                target_enemy_slot=5,
                potentials=base_pot,
                seed=r + 17,
            )
            esp_e.append(res_h.round_evalue)
        rows.append(
            {
                "name": entry.get("name", "unnamed"),
                "description": entry.get("description", ""),
                "clean_mean_e": round(float(np.mean(clean_e)), 4),
                "esp_mean_e": round(float(np.mean(esp_e)), 4),
            }
        )
    atomic_write_json(Path(args.out), {"ablations": rows})
    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
