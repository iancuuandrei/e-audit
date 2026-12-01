"""Command-line interface for Server-Native Counterfactual E-AUDIT."""

from __future__ import annotations

import argparse
import json
import math
import time
from typing import Any

import numpy as np
import torch

from e_audit.config import MODEL_PRESETS
from e_audit.data.loaders import build_synthetic_corridor_arena, simulate_round_on_navgraph
from e_audit.eval.epistemic_audit import (
    no_free_advantage_bound,
    sparse_toggle_mixture_eprocess,
)
from e_audit.eval.pipeline import audit_player_round_ecrt
from e_audit.models.scorer import NeuralOccludedActionScorer, count_parameters, gro_ecrt_loss
from e_audit.native.accel import native_available
from e_audit.optim.muon import build_hybrid_optimizer


def _cmd_inspect_presets(_args: argparse.Namespace) -> None:
    rows: list[dict[str, Any]] = []
    for name, cfg in MODEL_PRESETS.items():
        model = NeuralOccludedActionScorer(cfg)
        trainable = count_parameters(model, trainable_only=True)
        rows.append(
            {
                "preset": name,
                "d_model": cfg.d_model,
                "n_layers": cfg.n_layers,
                "n_heads": cfg.n_heads,
                "num_counterfactuals": cfg.num_counterfactuals,
                "trainable_params": trainable,
                "trainable_millions": round(trainable / 1e6, 3),
            }
        )
    print(json.dumps({"native_cpp_loaded": native_available(), "presets": rows}, indent=2))


def _cmd_nav_audit_demo(args: argparse.Namespace) -> None:
    """Run Server-Native NavMesh Model-X E-CRT on clean vs closet-ESP simulated rounds."""
    cfg = MODEL_PRESETS["fast_1m"]
    graph = build_synthetic_corridor_arena()
    n_rounds = int(args.rounds)

    # Zero mass on left side of concrete wall for hidden enemy behind wall
    base_pot = np.zeros((32, graph.num_nodes), dtype=np.float64)
    base_pot[:, graph.coords[:, 0] <= 100.0] = 8.0

    clean_e: list[float] = []
    cheat_e: list[float] = []
    t0 = time.perf_counter()
    for r in range(n_rounds):
        rnd_c, _ = simulate_round_on_navgraph(graph, steps=32, esp_strength=0.0, seed=100 + r)
        res_c = audit_player_round_ecrt(
            rnd_c, graph, cfg, player_slot=0, target_enemy_slot=5, potentials=base_pot, seed=r
        )
        clean_e.append(res_c.round_evalue)

        # Closet cheater toggles wall-tracking (within ~8 deg) on 40% of rounds
        esp = 0.85 if (r % 5 < 2) else 0.0
        rnd_h, _ = simulate_round_on_navgraph(graph, steps=32, esp_strength=esp, seed=500 + r)
        res_h = audit_player_round_ecrt(
            rnd_h, graph, cfg, player_slot=0, target_enemy_slot=5, potentials=base_pot, seed=r + 99
        )
        cheat_e.append(res_h.round_evalue)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    clean_wealth = float(sparse_toggle_mixture_eprocess(np.array([clean_e]))[0])
    cheat_wealth = float(sparse_toggle_mixture_eprocess(np.array([cheat_e]))[0])
    thresh = math.log(1.0 / cfg.alpha_fpr)
    print(
        json.dumps(
            {
                "native_cpp_loaded": native_available(),
                "rounds_audited": n_rounds,
                "ms_per_round": round(elapsed_ms / (2 * n_rounds), 2),
                "alpha_fpr_target": cfg.alpha_fpr,
                "log_threshold": round(thresh, 3),
                "clean_mean_evalue": round(float(np.mean(clean_e)), 4),
                "clean_max_log_wealth": round(clean_wealth, 4),
                "clean_flagged": clean_wealth >= thresh,
                "closet_esp_mean_evalue": round(float(np.mean(cheat_e)), 4),
                "closet_esp_max_log_wealth": round(cheat_wealth, 4),
                "closet_esp_flagged": cheat_wealth >= thresh,
                "no_free_advantage_max_winrate_delta": round(
                    no_free_advantage_bound(n_rounds, alpha=cfg.alpha_fpr), 4
                ),
            },
            indent=2,
        )
    )


def _cmd_smoke_train(args: argparse.Namespace) -> None:
    cfg = MODEL_PRESETS[args.preset]
    torch.manual_seed(13)
    model = NeuralOccludedActionScorer(cfg)
    opt = build_hybrid_optimizer(model, adam_lr=3e-4)

    history: list[dict[str, float]] = []
    bsz, steps, m_cf = 8, 24, 16
    for step in range(args.steps):
        p_feat = torch.randn(bsz, steps, cfg.player_feat_dim)
        rel_true = torch.randn(bsz, steps, cfg.rel_enemy_feat_dim) + 0.35
        rel_cf = torch.randn(bsz, m_cf, steps, cfg.rel_enemy_feat_dim)
        occ = torch.ones(bsz, steps)

        opt.zero_grad(set_to_none=True)
        s_true = model(p_feat, rel_true, occ)
        s_cf = model(
            p_feat.unsqueeze(1).expand(-1, m_cf, -1, -1).reshape(bsz * m_cf, steps, -1),
            rel_cf.reshape(bsz * m_cf, steps, -1),
            occ.unsqueeze(1).expand(-1, m_cf, -1).reshape(bsz * m_cf, steps),
        ).view(bsz, m_cf)
        loss = gro_ecrt_loss(s_true, s_cf)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        history.append({"step": float(step), "gro_neg_log_e": round(float(loss.item()), 4)})
    print(json.dumps({"preset": args.preset, "history": history}, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(prog="e-audit", description="Server-Native E-AUDIT CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_inspect = sub.add_parser("inspect-presets", help="Inspect server-native scorer presets.")
    p_inspect.set_defaults(func=_cmd_inspect_presets)

    p_nav = sub.add_parser("nav-audit-demo", help="Run NavMesh Model-X E-CRT demo.")
    p_nav.add_argument("--rounds", type=int, default=20)
    p_nav.set_defaults(func=_cmd_nav_audit_demo)

    p_smoke = sub.add_parser("smoke-train", help="Run GRO E-CRT scorer smoke training.")
    p_smoke.add_argument("--preset", default="tiny", choices=list(MODEL_PRESETS))
    p_smoke.add_argument("--steps", type=int, default=3)
    p_smoke.set_defaults(func=_cmd_smoke_train)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
