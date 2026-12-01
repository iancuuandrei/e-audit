"""Comprehensive tests for E-AUDIT v2 (2025-2026 SOTA Math, Physics & C++20 Kernels)."""

from __future__ import annotations

import math

import numpy as np
import torch

from e_audit.config import MODEL_PRESETS
from e_audit.data.loaders import build_synthetic_corridor_arena, simulate_lookaway_dma_radar_round
from e_audit.data.schema import (
    WEAPON_CLASS_C4,
    WEAPON_CLASS_GRENADE,
    WEAPON_CLASS_KNIFE,
    classify_weapon_id,
    classify_weapon_name,
    infer_deterministic_footsteps,
)
from e_audit.eval.epistemic_audit import (
    adaptive_kernel_betting_eprocess,
    bidirectional_ecrt_evalue,
    doubly_robust_ecrt_evalue,
    fleet_ebh_ban_wave,
    match_block_eprocess,
    vovk_wang_portfolio_eprocess,
)
from e_audit.eval.phantom_probes import RandomizedPhantomProbeAuditor
from e_audit.eval.pipeline import audit_player_round_ecrt
from e_audit.models.pmbm import Exact5PMBMFilter
from e_audit.models.schrodinger_bridge import (
    JointTeamStrategyBridge,
    KineticNavBridge5V,
    NavMeshSchrodingerBridge,
)
from e_audit.physics.navmesh import (
    build_grid_navgraph,
    build_grid_pvs_bitset,
    compute_site_affinity,
    fit_dirichlet_pro_transition_prior,
)
from e_audit.physics.sensor_envelope import PhysicalSensorEnvelope
from e_audit.physics.steam_audio import SteamAudioMapModel, fibonacci_sphere_directions


def test_rabiner_matches_log_domain_to_machine_precision_and_supports_causal() -> None:
    rng = np.random.default_rng(11)
    g = build_grid_navgraph(12, 12)
    b = NavMeshSchrodingerBridge(g)
    pot = rng.uniform(0.0, 5.0, size=(16, g.num_nodes)).astype(np.float64)

    _, _, lg_log = b.sample_counterfactual_trajectories(pot, num_samples=16, solver="log", seed=7)
    _, _, lg_rab = b.sample_counterfactual_trajectories(
        pot, num_samples=16, solver="rabiner", causal_only=False, seed=7
    )
    p_log = np.exp(lg_log - np.max(lg_log, axis=1, keepdims=True))
    p_log /= np.sum(p_log, axis=1, keepdims=True)
    p_rab = np.exp(lg_rab - np.max(lg_rab, axis=1, keepdims=True))
    p_rab /= np.sum(p_rab, axis=1, keepdims=True)
    assert np.allclose(p_log, p_rab, atol=1e-12)
    assert math.isfinite(b.last_log_z)

    # Collider-free causal forward filtering must produce valid normalized posteriors & paths
    nodes_c, xyz_c, lg_c = b.sample_counterfactual_trajectories(
        pot, num_samples=32, solver="rabiner", causal_only=True, seed=9
    )
    assert nodes_c.shape == (32, 16)
    assert xyz_c.shape == (32, 16, 3)
    p_c = np.exp(lg_c - np.max(lg_c, axis=1, keepdims=True))
    p_c /= np.sum(p_c, axis=1, keepdims=True)
    assert np.allclose(p_c.sum(axis=1), 1.0, atol=1e-10)


def test_cpp_pmbm_exact5_batch_parity() -> None:
    rng = np.random.default_rng(23)
    flt = Exact5PMBMFilter(5)
    for n in (2, 3, 4, 5):
        ll = rng.normal(0.0, 1.2, size=(16, n, n)).astype(np.float64)
        m_cpp = flt.exact_association_marginals_batch(ll, use_native=True)
        m_py = flt.exact_association_marginals_batch(ll, use_native=False)
        assert np.allclose(m_cpp, m_py, atol=1e-12)
        assert np.allclose(m_cpp.sum(axis=-1), 1.0, atol=1e-10)


def test_pvs_wall_occlusion_he_carved_smoke_and_grounded_footsteps() -> None:
    wall = np.zeros((10, 10), dtype=np.bool_)
    wall[5, :] = True
    g = build_grid_navgraph(10, 10, spacing_units=128.0, wall_mask=wall)
    pvs = build_grid_pvs_bitset(10, 10, wall)
    env = PhysicalSensorEnvelope(MODEL_PRESETS["tiny"])

    # Teammate on left side (x < 0) looking +x toward solid wall at x=5
    left_idx = int(np.where(g.coords[:, 0] < -300.0)[0][0])
    right_mask = g.coords[:, 0] > 150.0
    t_pos = g.coords[left_idx][None, None, :]
    pot_pvs = env.team_potentials_round(
        g.coords,
        t_pos,
        np.zeros((1, 1), dtype=np.float32),
        np.ones((1, 1), dtype=np.bool_),
        np.zeros((1, 1), dtype=np.float32),
        [np.zeros((0, 3), dtype=np.float32)],
        pvs_any_bits=pvs,
    )
    # ZERO killing potential may leak through the solid concrete wall!
    assert float(np.max(pot_pvs[0, right_mask])) == 0.0

    # HE grenade blast carves temporary hole inside an active smoke cloud
    open_g = build_grid_navgraph(8, 8, spacing_units=128.0)
    obs = np.array([[[-400.0, 0.0, 0.0]]], dtype=np.float32)
    smoke_c = [np.array([[0.0, 0.0, 0.0]], dtype=np.float32)]
    he_c = [np.array([[0.0, 0.0, 0.0]], dtype=np.float32)]
    pot_smoked = env.team_potentials_round(
        open_g.coords, obs, np.zeros((1, 1), dtype=np.float32),
        np.ones((1, 1), dtype=np.bool_), np.zeros((1, 1), dtype=np.float32),
        smoke_c, team_pitches_deg=np.zeros((1, 1), dtype=np.float32),
    )
    pot_carved = env.team_potentials_round(
        open_g.coords, obs, np.zeros((1, 1), dtype=np.float32),
        np.ones((1, 1), dtype=np.bool_), np.zeros((1, 1), dtype=np.float32),
        smoke_c, team_pitches_deg=np.zeros((1, 1), dtype=np.float32),
        he_centers_per_step=he_c,
    )
    assert float(np.sum(pot_carved > 0)) > float(np.sum(pot_smoked > 0))

    # Mid-air jump (grounded=False) must NOT trigger running footsteps; weapon IDs map cleanly
    vel = np.array([[[220.0, 0.0, 0.0], [220.0, 0.0, 0.0]]], dtype=np.float32)
    alive = np.ones((1, 2), dtype=np.bool_)
    walk = np.zeros((1, 2), dtype=np.bool_)
    grounded = np.array([[True, False]], dtype=np.bool_)
    fs = infer_deterministic_footsteps(vel, alive, walk, grounded=grounded)
    assert bool(fs[0, 0]) is True and bool(fs[0, 1]) is False
    assert classify_weapon_id(49) == WEAPON_CLASS_C4
    assert classify_weapon_id(44) == WEAPON_CLASS_GRENADE
    assert classify_weapon_id(507) == WEAPON_CLASS_KNIFE
    assert classify_weapon_name("weapon_m4a1_silencer") == (0, True)


def test_5v_kinetic_ctmc_joint5_strategy_and_dirichlet_pro_prior() -> None:
    g = build_synthetic_corridor_arena()
    audio = SteamAudioMapModel.from_navgraph(g)
    assert fibonacci_sphere_directions(16).shape == (16, 3)

    # 5V Kinetic CTMC preserves non-negativity & unit probability mass via Jensen Uniformization
    k_bridge = KineticNavBridge5V(g)
    st = np.zeros(k_bridge.n_states, dtype=np.float64)
    st[0] = 1.0  # start at node 0 heading EAST
    nxt = k_bridge.propagate_step(st, dt_sec=0.125, order_p=5)
    assert np.all(nxt >= -1e-12)
    assert abs(float(np.sum(nxt)) - 1.0) < 1e-10
    assert abs(float(np.sum(k_bridge.marginal_over_nodes(nxt))) - 1.0) < 1e-10

    # Tier-1 Joint-5 Strategy Mixture SB shifts posterior toward Site A when Site A is favored
    site_a = int(np.argmax(g.coords[:, 1]))
    site_b = int(np.argmin(g.coords[:, 1]))
    xi = compute_site_affinity(audio.apsp_dist, site_a, site_b)
    j_bridge = JointTeamStrategyBridge(g, xi)
    pot = np.zeros((12, g.num_nodes), dtype=np.float64)
    pot[:, xi < 0.0] = 4.0  # kill mass near Site B -> forces posterior toward A_exec!
    jn, jxyz, strat_post = j_bridge.sample_joint_team_counterfactuals(
        pot, num_enemies=5, num_samples=16, causal_only=True, seed=5
    )
    assert jn.shape == (16, 5, 12) and jxyz.shape == (16, 5, 12, 3)
    assert strat_post["A_exec"] > strat_post["B_exec"]

    # Dirichlet-smoothed CounterStrike-1K pro prior stays column-stochastic with exact Neumann walls
    fake_pro_trajs = [np.array([0, 1, 2, 1, 0], dtype=np.int32) for _ in range(20)]
    flw, bip, bidx, blw = fit_dirichlet_pro_transition_prior(g, fake_pro_trajs)
    col_sums = np.zeros(g.num_nodes, dtype=np.float64)
    for k in range(g.num_edges):
        col_sums[int(g.indices[k])] += math.exp(float(flw[k]))
    assert np.allclose(col_sums, 1.0, atol=1e-9)
    assert bip.shape[0] == g.num_nodes + 1 and bidx.shape[0] == blw.shape[0] == g.num_edges


def test_doubly_robust_bidirectional_match_block_ebh_and_model_free_probes() -> None:
    torch.manual_seed(17)
    # 1. Doubly-Robust dCRT exact null expectation == 1.0
    s_true = torch.randn(2000, 1, dtype=torch.float64)
    s_cf = torch.randn(2000, 1, 64, dtype=torch.float64)
    meta = torch.randn(2000, 1, dtype=torch.float64) * 0.5
    e_dr = doubly_robust_ecrt_evalue(s_true, s_cf, action_meta_baseline=meta)
    assert abs(float(e_dr.mean().item()) - 1.0) < 0.06

    # 2. Bidirectional E-CRT catches deliberate look-away anti-alignment (s_true << s_cf)!
    e_anti = bidirectional_ecrt_evalue(
        torch.full((16, 1), -4.0, dtype=torch.float64),
        torch.zeros((16, 1, 64), dtype=torch.float64),
    )
    assert float(e_anti.mean().item()) > 8.0

    # 3. Adaptive kernel betting & Match-block averaging control null while catching H1
    rng = np.random.default_rng(31)
    null_e = rng.exponential(1.0, size=(128, 30))
    alt_e = rng.exponential(2.5, size=(32, 30))
    assert float(np.mean(adaptive_kernel_betting_eprocess(alt_e))) > float(
        np.mean(adaptive_kernel_betting_eprocess(null_e))
    )
    lw_clean, _ = match_block_eprocess([rng.exponential(1.0, size=24) for _ in range(10)])
    lw_cheat, _ = match_block_eprocess([rng.exponential(3.5, size=24) for _ in range(10)])
    assert lw_cheat > lw_clean + 3.0

    # 4. Fleet-wide e-BH ban-wave FDR control over 5,000 accounts
    fleet_e = np.concatenate([rng.exponential(1.0, size=4950), np.full(50, 1e6)])
    flagged, k_star = fleet_ebh_ban_wave(fleet_e, fdr_alpha=1e-3)
    assert k_star == 50 and int(np.sum(flagged[:4950])) == 0 and int(np.sum(flagged[4950:])) == 50

    # 5. Model-Free Randomized Occluded Phantom E-Probes: exact null (~1.0) + instant ESP power!
    g = build_synthetic_corridor_arena()
    audio = SteamAudioMapModel.from_navgraph(g)
    rnd_c, _ = simulate_lookaway_dma_radar_round(g, audio.apsp_dist, steps=20, is_dma_cheater=False)
    res_c = audit_player_round_ecrt(
        rnd_c, g, MODEL_PRESETS["tiny"], player_slot=0, target_enemy_slot=5,
        steam_audio=audio, causal_only=True, use_multimodal_dma=True, seed=3,
    )
    assert set(res_c.channel_evalues.keys()) == {
        "occluded_aim", "vuln_ttc", "asym_clear", "macro_rot", "steam_audio_portal"
    }
    port = vovk_wang_portfolio_eprocess(
        np.array([[v] for v in res_c.channel_evalues.values()], dtype=np.float64),
        channel_names=tuple(res_c.channel_evalues.keys()),
    )
    assert float(port["portfolio_max_log_wealth"]) >= 0.0  # type: ignore[arg-type]

    auditor = RandomizedPhantomProbeAuditor(hybrid_probe_weight=0.5)
    pool = res_c.counterfactual_xyz[:32]
    idx_star, ph_xyz = auditor.select_secret_phantom(pool, seed=42)
    rel = ph_xyz - rnd_c.positions[:, 0]
    esp_yaw = np.rad2deg(np.arctan2(rel[:, 1], rel[:, 0])).astype(np.float32)
    pr_esp = auditor.score_probe_round(
        rnd_c.positions[:, 0], esp_yaw, rnd_c.pitches_deg[:, 0],
        pool, np.ones(20, dtype=np.bool_), idx_star,
    )
    assert pr_esp.probe_evalue > 8.0


def test_preemptive_crash_hardening_edge_cases() -> None:
    """Stress-test real-world NaN, empty-round, >10-slot, OOM-len, and bad-grad edge cases."""
    from e_audit.data.loaders import _match_smoke_expiry, _norm_sid
    from e_audit.models.scorer import NeuralOccludedActionScorer, gro_ecrt_loss
    from e_audit.optim.muon import build_hybrid_optimizer

    # 1. SteamID float coercion & Source 2 smoke entityid reuse across rounds
    assert _norm_sid("76561198000000000.0") == "76561198000000000"
    assert _norm_sid("Player_3") == "Player_3"
    assert _match_smoke_expiry(86, 2000, {86: [3150, 46000]}, tick_rate=64) == 3150
    assert _match_smoke_expiry(86, 45000, {86: [3150, 46000]}, tick_rate=64) == 46000
    assert classify_weapon_name("USP-S") == (1, True)
    assert classify_weapon_name("M4A1-S") == (0, True)

    # 2. C++20 Rabiner + PVS potentials survive NaN potentials & k_team=12 (>10) without crash
    g = build_grid_navgraph(6, 6)
    b = NavMeshSchrodingerBridge(g)
    nan_pot = np.full((8, g.num_nodes), np.nan, dtype=np.float64)
    nodes, _xyz, lg = b.sample_counterfactual_trajectories(
        nan_pot, num_samples=8, causal_only=True, seed=1
    )
    assert nodes.shape == (8, 8) and np.all(np.isfinite(lg))

    env = PhysicalSensorEnvelope(MODEL_PRESETS["tiny"])
    pot12 = env.team_potentials_round(
        g.coords,
        np.zeros((4, 12, 3), dtype=np.float32),
        np.zeros((4, 12), dtype=np.float32),
        np.ones((4, 12), dtype=np.bool_),
        np.zeros((4, 12), dtype=np.float32),
        [np.zeros((0, 3), dtype=np.float32) for _ in range(4)],
        team_pitches_deg=np.zeros((4, 12), dtype=np.float32),
    )
    assert pot12.shape == (4, g.num_nodes) and np.all(np.isfinite(pot12))

    # 3. NeuralOccludedActionScorer handles T=0, NaN inputs, long T>max_seq_len, & chunked CF
    cfg = MODEL_PRESETS["tiny"]
    model = NeuralOccludedActionScorer(cfg)
    assert model(
        torch.zeros(2, 0, cfg.player_feat_dim),
        torch.zeros(2, 0, cfg.rel_enemy_feat_dim),
        torch.zeros(2, 0),
    ).shape == (2,)

    p_nan = torch.randn(2, 600, cfg.player_feat_dim)
    p_nan[0, 5, 0] = float("nan")
    r_true = torch.randn(2, 600, cfg.rel_enemy_feat_dim)
    r_cf = torch.randn(2, 12, 600, cfg.rel_enemy_feat_dim)
    occ = torch.ones(2, 600)
    s_t = model(p_nan, r_true, occ, max_seq_len=64)
    s_c = model.score_counterfactuals_chunked(p_nan, r_cf, occ, chunk_size=4, max_seq_len=64)
    loss = gro_ecrt_loss(s_t, s_c)
    assert torch.isfinite(loss)

    # 4. NorMuon optimizer skips NaN gradients cleanly without poisoning parameters
    opt = build_hybrid_optimizer(model, adam_lr=1e-3)
    for p in model.parameters():
        p.grad = torch.full_like(p, float("nan"))
    opt.step()
    assert all(torch.isfinite(p).all() for p in model.parameters())

