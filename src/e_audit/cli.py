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
from e_audit.data.loaders import (
    build_synthetic_corridor_arena,
    simulate_lookaway_dma_radar_round,
    simulate_round_on_navgraph,
)
from e_audit.eval.epistemic_audit import (
    fleet_ebh_ban_wave,
    no_free_advantage_bound,
    sparse_toggle_mixture_eprocess,
    vovk_wang_portfolio_eprocess,
)
from e_audit.eval.phantom_probes import RandomizedPhantomProbeAuditor
from e_audit.eval.pipeline import audit_player_round_ecrt
from e_audit.models.schrodinger_bridge import NavMeshSchrodingerBridge
from e_audit.models.scorer import NeuralOccludedActionScorer, count_parameters, gro_ecrt_loss
from e_audit.native.accel import native_available
from e_audit.optim.muon import build_hybrid_optimizer
from e_audit.physics.steam_audio import SteamAudioMapModel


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
    if n_rounds <= 0:
        raise ValueError(f"--rounds must be >= 1, got {n_rounds}")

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
    n_steps = int(args.steps)
    if n_steps <= 0:
        raise ValueError(f"--steps must be >= 1, got {n_steps}")
    cfg = MODEL_PRESETS[args.preset]
    torch.manual_seed(13)
    model = NeuralOccludedActionScorer(cfg)
    opt = build_hybrid_optimizer(model, adam_lr=3e-4)

    history: list[dict[str, float]] = []
    bsz, steps, m_cf = 8, 24, 16
    for step in range(n_steps):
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


def _cmd_benchmark_v2(args: argparse.Namespace) -> None:
    """Run SOTA v2 benchmark: Clean vs Look-Away 2D DMA Radar vs Model-Free Phantom E-Probes."""
    cfg = MODEL_PRESETS["fast_1m"]
    graph = build_synthetic_corridor_arena()
    audio = SteamAudioMapModel.from_navgraph(graph)
    n_rounds = int(args.rounds)
    if n_rounds <= 0:
        raise ValueError(f"--rounds must be >= 1, got {n_rounds}")

    base_pot = np.zeros((32, graph.num_nodes), dtype=np.float64)
    base_pot[:, graph.coords[:, 0] <= 100.0] = 8.0

    ch_names = ("occluded_aim", "vuln_ttc", "asym_clear", "macro_rot", "steam_audio_portal")
    clean_ch = np.ones((len(ch_names), n_rounds), dtype=np.float64)
    dma_ch = np.ones((len(ch_names), n_rounds), dtype=np.float64)
    probe_clean: list[float] = []
    probe_dma: list[float] = []
    auditor = RandomizedPhantomProbeAuditor(hybrid_probe_weight=0.5)
    bridge = NavMeshSchrodingerBridge(graph, stay_prob=cfg.stay_prob_walk)

    t0 = time.perf_counter()
    for r in range(n_rounds):
        rnd_c, _ = simulate_lookaway_dma_radar_round(
            graph, audio.apsp_dist, steps=32, is_dma_cheater=False, seed=200 + r
        )
        res_c = audit_player_round_ecrt(
            rnd_c, graph, cfg, player_slot=0, target_enemy_slot=5,
            potentials=base_pot, steam_audio=audio, causal_only=True,
            use_multimodal_dma=True, seed=r,
        )
        rnd_d, _ = simulate_lookaway_dma_radar_round(
            graph, audio.apsp_dist, steps=32, is_dma_cheater=True, seed=600 + r
        )
        res_d = audit_player_round_ecrt(
            rnd_d, graph, cfg, player_slot=0, target_enemy_slot=5,
            potentials=base_pot, steam_audio=audio, causal_only=True,
            use_multimodal_dma=True, seed=r + 99,
        )
        for ci, nm in enumerate(ch_names):
            clean_ch[ci, r] = res_c.channel_evalues.get(nm, 1.0)
            dma_ch[ci, r] = res_d.channel_evalues.get(nm, 1.0)

        # Model-Free Randomized Occluded Phantom E-Probe check
        _, pool_xyz, _ = bridge.sample_counterfactual_trajectories(
            base_pot, num_samples=32, causal_only=True, seed=700 + r
        )
        idx_star, phantom_xyz = auditor.select_secret_phantom(pool_xyz, seed=800 + r)
        occ = np.ones(32, dtype=np.bool_)
        pr_c = auditor.score_probe_round(
            rnd_c.positions[:, 0], rnd_c.yaws_deg[:, 0], rnd_c.pitches_deg[:, 0],
            pool_xyz, occ, idx_star, passive_evalue=res_c.round_evalue,
        )
        # Unfiltered memory-ESP player snaps occluded yaw toward the injected phantom!
        rel = phantom_xyz - rnd_d.positions[:, 0]
        esp_yaw = np.rad2deg(np.arctan2(rel[:, 1], rel[:, 0])).astype(np.float32)
        pr_d = auditor.score_probe_round(
            rnd_d.positions[:, 0], esp_yaw, rnd_d.pitches_deg[:, 0],
            pool_xyz, occ, idx_star, passive_evalue=res_d.round_evalue,
        )
        probe_clean.append(pr_c.probe_evalue)
        probe_dma.append(pr_d.probe_evalue)

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    clean_port = vovk_wang_portfolio_eprocess(clean_ch, channel_names=ch_names)
    dma_port = vovk_wang_portfolio_eprocess(dma_ch, channel_names=ch_names)

    # Simulate 10,000-account fleet e-BH ban wave (99% clean, 1% DMA cheaters)
    rng = np.random.default_rng(13)
    fleet_e = np.concatenate([
        rng.exponential(1.0, size=9900),
        np.full(100, math.exp(14.0)),
    ])
    flagged, k_star = fleet_ebh_ban_wave(fleet_e, fdr_alpha=1e-3)
    fp_fleet = int(np.sum(flagged[:9900]))
    tp_fleet = int(np.sum(flagged[9900:]))

    print(
        json.dumps(
            {
                "native_cpp_loaded": native_available(),
                "rounds_audited": n_rounds,
                "ms_per_round_multimodal_causal": round(elapsed_ms / (2 * n_rounds), 2),
                "clean_portfolio_max_log_wealth": round(
                    float(clean_port["portfolio_max_log_wealth"]), 4  # type: ignore[arg-type]
                ),
                "lookaway_dma_portfolio_max_log_wealth": round(
                    float(dma_port["portfolio_max_log_wealth"]), 4  # type: ignore[arg-type]
                ),
                "lookaway_dma_per_channel_log_wealth": {
                    k: round(v, 3)
                    for k, v in dma_port["per_channel_log_wealth"].items()  # type: ignore[union-attr]
                },
                "model_free_probe_clean_mean_e": round(float(np.mean(probe_clean)), 4),
                "model_free_probe_esp_mean_e": round(float(np.mean(probe_dma)), 4),
                "fleet_ebh_10k_accounts": {"flagged": k_star, "tp": tp_fleet, "fp": fp_fleet},
            },
            indent=2,
        )
    )


def main() -> None:
    parser = argparse.ArgumentParser(prog="e-audit", description="Server-Native E-AUDIT CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_inspect = sub.add_parser("inspect-presets", help="Inspect server-native scorer presets.")
    p_inspect.set_defaults(func=_cmd_inspect_presets)

    p_nav = sub.add_parser("nav-audit-demo", help="Run NavMesh Model-X E-CRT demo.")
    p_nav.add_argument("--rounds", type=int, default=20)
    p_nav.set_defaults(func=_cmd_nav_audit_demo)

    p_v2 = sub.add_parser(
        "benchmark-v2",
        help="Run 2025-2026 SOTA benchmark (Causal Rabiner, Look-Away DMA, E-Probes, e-BH).",
    )
    p_v2.add_argument("--rounds", type=int, default=20)
    p_v2.set_defaults(func=_cmd_benchmark_v2)

    p_smoke = sub.add_parser("smoke-train", help="Run GRO E-CRT scorer smoke training.")
    p_smoke.add_argument("--preset", default="tiny", choices=list(MODEL_PRESETS))
    p_smoke.add_argument("--steps", type=int, default=3)
    p_smoke.set_defaults(func=_cmd_smoke_train)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
