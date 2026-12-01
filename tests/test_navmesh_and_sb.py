"""Tests for NavMesh Neumann walls, Sensor Envelope, Twisted Reflected SB, 5!-PMBM, & Scorers."""

from __future__ import annotations

import numpy as np
import torch

from e_audit.config import MODEL_PRESETS
from e_audit.data.loaders import build_synthetic_corridor_arena, simulate_round_on_navgraph
from e_audit.eval.pipeline import audit_player_round_ecrt
from e_audit.models.pmbm import Exact5PMBMFilter
from e_audit.models.schrodinger_bridge import NavMeshSchrodingerBridge
from e_audit.models.scorer import (
    NeuralOccludedActionScorer,
    count_parameters,
    gro_ecrt_loss,
)
from e_audit.optim.muon import build_hybrid_optimizer
from e_audit.physics.navmesh import build_grid_navgraph
from e_audit.physics.sensor_envelope import PhysicalSensorEnvelope


def test_navmesh_twisted_sb_respects_solid_wall_and_conserves_probability() -> None:
    # Two completely disconnected rooms separated by an impenetrable wall
    wall = np.zeros((6, 6), dtype=np.bool_)
    wall[3, :] = True
    graph = build_grid_navgraph(6, 6, spacing_units=100.0, wall_mask=wall)
    bridge = NavMeshSchrodingerBridge(graph, stay_prob=0.3)

    left_nodes = np.where(graph.coords[:, 0] < 0.0)[0]
    right_nodes = np.where(graph.coords[:, 0] > 0.0)[0]
    pot = np.zeros((10, graph.num_nodes), dtype=np.float64)

    log_a, _log_b, log_g = bridge.forward_backward(pot, pin_nodes={0: int(left_nodes[0])})
    probs_end = np.exp(log_a[-1])
    # Exact Neumann boundary: strictly zero mass can leak into the disconnected right room!
    assert abs(float(np.sum(probs_end)) - 1.0) < 1e-6
    assert float(np.sum(probs_end[right_nodes])) < 1e-10
    assert abs(float(np.sum(np.exp(log_g[-1]))) - 1.0) < 1e-6


def test_sensor_envelope_smoke_blocks_los_killing_and_gunfire_masks_footsteps() -> None:
    cfg = MODEL_PRESETS["fast_1m"]
    env = PhysicalSensorEnvelope(cfg)
    nodes = np.array([[500.0, 0.0, 0.0], [900.0, 0.0, 0.0]], dtype=np.float32)
    observer = np.array([[0.0, 0.0, 0.0]], dtype=np.float32)
    yaws = np.array([0.0], dtype=np.float32)
    alive = np.array([True])
    flash = np.array([0.0], dtype=np.float32)

    # Clear line-of-sight kills probability mass (+los_killing_potential)
    pot_clear = env.team_feynman_kac_potential(
        nodes, observer, yaws, alive, flash, np.zeros((0, 3), dtype=np.float32)
    )
    assert float(pot_clear[0]) > 4.0

    # Smoke cloud at (300, 0, 0) shields everything behind it (strictly zero killing penalty!)
    smoke = np.array([[300.0, 0.0, 0.0]], dtype=np.float32)
    pot_smoked = env.team_feynman_kac_potential(nodes, observer, yaws, alive, flash, smoke)
    assert np.allclose(pot_smoked, 0.0)

    # Competing gunfire & flashbang reduce acoustic audibility of a distant footstep
    d = np.array([850.0], dtype=np.float32)
    p_quiet = float(env.acoustic_audibility_prob(d, "footstep")[0])
    p_masked = float(
        env.acoustic_audibility_prob(d, "footstep", competing_gunshots=3, flash_duration=1.5)[0]
    )
    assert p_masked < p_quiet - 0.3


def test_exact_5_pmbm_permutation_and_silence_evidence() -> None:
    pmbm = Exact5PMBMFilter(max_enemies=5)
    assert pmbm.perms[5].shape == (120, 5)
    # Strongly diagonal log-likelihood -> identity assignment near 1.0, doubly stochastic!
    ll = np.full((5, 5), -5.0, dtype=np.float64)
    np.fill_diagonal(ll, 0.0)
    perm_probs, marginal = pmbm.exact_association_posteriors(ll)
    assert abs(float(perm_probs.sum()) - 1.0) < 1e-8
    assert np.allclose(marginal.sum(axis=0), 1.0, atol=1e-6)
    assert np.allclose(marginal.sum(axis=1), 1.0, atol=1e-6)
    assert float(np.min(np.diag(marginal))) > 0.95

    # Silence under high audibility must sharply decrease P(run)
    p0 = np.array([1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0], dtype=np.float64)
    p_silent = pmbm.update_imm_mode_with_silence(p0, footstep_heard=False, audibility_prob=0.95)
    p_loud = pmbm.update_imm_mode_with_silence(p0, footstep_heard=True, audibility_prob=0.95)
    assert p_silent[2] < 0.15
    assert p_loud[2] > 0.95


def test_end_to_end_navmesh_ecrt_separates_clean_from_closet_esp() -> None:
    cfg = MODEL_PRESETS["tiny"]
    graph = build_synthetic_corridor_arena()
    base_pot = np.zeros((28, graph.num_nodes), dtype=np.float64)
    base_pot[:, graph.coords[:, 0] <= 100.0] = 8.0

    clean_es = []
    esp_es = []
    for r in range(12):
        rc, _ = simulate_round_on_navgraph(graph, steps=28, esp_strength=0.0, seed=10 + r)
        clean_es.append(
            audit_player_round_ecrt(
                rc, graph, cfg, player_slot=0, target_enemy_slot=5, potentials=base_pot, seed=r
            ).round_evalue
        )
        rh, _ = simulate_round_on_navgraph(graph, steps=28, esp_strength=0.85, seed=210 + r)
        esp_es.append(
            audit_player_round_ecrt(
                rh, graph, cfg, player_slot=0, target_enemy_slot=5, potentials=base_pot, seed=r + 33
            ).round_evalue
        )
    assert float(np.mean(esp_es)) > float(np.mean(clean_es)) * 2.0


def test_all_presets_and_neural_gro_scorer_train_step() -> None:
    counts = {
        name: count_parameters(NeuralOccludedActionScorer(cfg))
        for name, cfg in MODEL_PRESETS.items()
    }
    assert counts["tiny"] < counts["fast_1m"] < counts["pro_4m"]

    cfg = MODEL_PRESETS["tiny"]
    model = NeuralOccludedActionScorer(cfg)
    opt = build_hybrid_optimizer(model, adam_lr=3e-4)
    p = torch.randn(4, 12, cfg.player_feat_dim)
    r_true = torch.randn(4, 12, cfg.rel_enemy_feat_dim)
    r_cf = torch.randn(4, 8, 12, cfg.rel_enemy_feat_dim)
    occ = torch.ones(4, 12)

    opt.zero_grad(set_to_none=True)
    s_t = model(p, r_true, occ)
    s_cf = model(
        p.unsqueeze(1).expand(-1, 8, -1, -1).reshape(32, 12, -1),
        r_cf.reshape(32, 12, -1),
        occ.unsqueeze(1).expand(-1, 8, -1).reshape(32, 12),
    ).view(4, 8)
    loss = gro_ecrt_loss(s_t, s_cf)
    assert torch.isfinite(loss)
    loss.backward()
    opt.step()
