"""Benchmark harness: Server-Native NavMesh Model-X E-CRT Clean FPR vs Closet-ESP Recall."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

from e_audit.config import MODEL_PRESETS
from e_audit.data.loaders import build_synthetic_corridor_arena, simulate_round_on_navgraph
from e_audit.eval.epistemic_audit import (
    no_free_advantage_bound,
    sparse_toggle_mixture_eprocess,
)
from e_audit.eval.pipeline import audit_player_round_ecrt
from e_audit.eval.visualizer import export_forensic_round_bundle
from e_audit.runtime.resilient_io import atomic_write_json


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Server-Native E-AUDIT benchmark.")
    parser.add_argument("--matches", type=int, default=10)
    parser.add_argument("--rounds", type=int, default=20)
    parser.add_argument("--out", default="results/server_native_benchmark.json")
    parser.add_argument(
        "--forensic-out",
        default=None,
        help="Optional output path for sample forensic round JSON bundle.",
    )
    args = parser.parse_args()
    if args.matches <= 0:
        raise ValueError(f"--matches must be >= 1, got {args.matches}")
    if args.rounds <= 0:
        raise ValueError(f"--rounds must be >= 1, got {args.rounds}")

    forensic_out = (
        Path(args.forensic_out)
        if args.forensic_out is not None
        else Path(args.out).with_name("sample_forensic_round.json")
    )

    cfg = MODEL_PRESETS["fast_1m"]
    graph = build_synthetic_corridor_arena()
    base_pot = np.zeros((28, graph.num_nodes), dtype=np.float64)
    base_pot[:, graph.coords[:, 0] <= 100.0] = 8.0

    clean_mat = np.empty((args.matches, args.rounds), dtype=np.float64)
    cheat_mat = np.empty((args.matches, args.rounds), dtype=np.float64)
    last_bundle_saved = False

    for m in range(args.matches):
        for r in range(args.rounds):
            rnd_c, _ = simulate_round_on_navgraph(
                graph, steps=28, esp_strength=0.0, seed=1000 * m + r
            )
            res_c = audit_player_round_ecrt(
                rnd_c, graph, cfg, player_slot=0, target_enemy_slot=5, potentials=base_pot, seed=r
            )
            clean_mat[m, r] = res_c.round_evalue

            esp = 0.65 if (r % 4 < 2) else 0.0
            rnd_h, _ = simulate_round_on_navgraph(
                graph, steps=28, esp_strength=esp, seed=9000 + 1000 * m + r
            )
            res_h = audit_player_round_ecrt(
                rnd_h,
                graph,
                cfg,
                player_slot=0,
                target_enemy_slot=5,
                potentials=base_pot,
                seed=r + 50,
            )
            cheat_mat[m, r] = res_h.round_evalue
            if not last_bundle_saved and esp > 0.0:
                export_forensic_round_bundle(
                    forensic_out,
                    graph=graph,
                    player_xyz=rnd_h.positions[:, 0, :],
                    true_enemy_xyz=rnd_h.positions[:, 5, :],
                    counterfactual_xyz=res_h.counterfactual_xyz,
                    round_evalue=res_h.round_evalue,
                    cum_log_wealth=math.log(max(res_h.round_evalue, 1e-6)),
                )
                last_bundle_saved = True

    thresh = math.log(1.0 / cfg.alpha_fpr)
    clean_w = sparse_toggle_mixture_eprocess(clean_mat)
    cheat_w = sparse_toggle_mixture_eprocess(cheat_mat)
    report = {
        "matches": args.matches,
        "rounds_per_match": args.rounds,
        "alpha_fpr": cfg.alpha_fpr,
        "clean_mean_evalue": round(float(clean_mat.mean()), 4),
        "clean_empirical_fpr": float(np.mean(clean_w >= thresh)),
        "closet_esp_mean_evalue": round(float(cheat_mat.mean()), 4),
        "closet_esp_recall": float(np.mean(cheat_w >= thresh)),
        "no_free_advantage_delta_u": round(
            no_free_advantage_bound(args.rounds, alpha=cfg.alpha_fpr), 4
        ),
    }
    atomic_write_json(Path(args.out), report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
