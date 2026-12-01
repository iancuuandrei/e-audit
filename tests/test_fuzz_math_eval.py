"""Adversarial fuzz & edge-case tests for E-AUDIT math, evaluation, probes, pipeline, & CLI."""

from __future__ import annotations

import argparse
import json
import math
import warnings
from pathlib import Path

import numpy as np
import pytest
import torch

from e_audit.cli import _cmd_benchmark_v2, _cmd_nav_audit_demo, _cmd_smoke_train
from e_audit.config import MODEL_PRESETS
from e_audit.data.loaders import (
    build_synthetic_corridor_arena,
    simulate_lookaway_dma_radar_round,
    simulate_round_on_navgraph,
)
from e_audit.data.schema import CanonicalRound
from e_audit.eval import pipeline as pipeline_mod
from e_audit.eval.epistemic_audit import (
    CalibratedEProcessParams,
    _esr_row_logspace,
    adaptive_kernel_betting_eprocess,
    bidirectional_ecrt_evalue,
    calibrate_null_eprocess,
    causal_bluff_decomposition,
    doubly_robust_ecrt_evalue,
    e_shiryaev_roberts,
    ecrt_counterfactual_step_evalue,
    evaluate_audit_scores,
    fleet_ebh_ban_wave,
    match_block_eprocess,
    model_x_ecrt_evalue,
    no_free_advantage_bound,
    physical_bluff_score,
    sparse_toggle_mixture_eprocess,
    vovk_wang_portfolio_eprocess,
)
from e_audit.eval.phantom_probes import RandomizedPhantomProbeAuditor
from e_audit.eval.pipeline import _dma_multimodal_scores_numpy, audit_player_round_ecrt
from e_audit.eval.visualizer import export_forensic_round_bundle
from e_audit.native.accel import dma_multimodal_scores_native, native_available
from e_audit.physics.navmesh import compute_site_affinity
from e_audit.physics.steam_audio import SteamAudioMapModel


def _strict_json_loads(text: str) -> object:
    def _reject_const(token: str) -> None:
        raise ValueError(f"Non-standard JSON constant found: {token}")

    return json.loads(text, parse_constant=_reject_const)


# ---------------------------------------------------------------------------
# 1. epistemic_audit.py fuzz & boundary tests
# ---------------------------------------------------------------------------


def test_calibrate_null_and_evaluate_edge_cases() -> None:
    good = np.zeros((4, 10), dtype=np.float64)

    for bad_alpha in (0.0, -0.1, 1.0, 1.5, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            calibrate_null_eprocess(good, alpha=bad_alpha)

    with pytest.raises(ValueError):
        calibrate_null_eprocess(good, gamma=0.0)
    with pytest.raises(ValueError):
        calibrate_null_eprocess(good, eta=0.0)
    with pytest.raises(ValueError):
        calibrate_null_eprocess(good, eta=1.5)
    with pytest.raises(ValueError):
        calibrate_null_eprocess(good, safety_margin=-0.01)

    for empty_shape in ((0, 10), (5, 0), (0, 0)):
        with pytest.raises(ValueError):
            calibrate_null_eprocess(np.empty(empty_shape, dtype=np.float64))

    # Constant (zero-variance) calibration array
    const_cal = np.full((8, 20), 0.25, dtype=np.float64)
    p_const = calibrate_null_eprocess(const_cal, alpha=1e-3)
    assert math.isfinite(p_const.psi) and math.isfinite(p_const.cusum_drift)
    assert math.isfinite(p_const.cusum_threshold) and p_const.cusum_threshold > 0.0

    # Partial NaN/Inf and All-NaN calibration arrays
    noisy = np.array([[0.1, np.nan, np.inf, -np.inf], [-0.2, 0.3, np.nan, 0.0]], dtype=np.float64)
    p_noisy = calibrate_null_eprocess(noisy, alpha=1e-2)
    assert math.isfinite(p_noisy.psi) and math.isfinite(p_noisy.cusum_threshold)

    all_nan = np.full((3, 5), np.nan, dtype=np.float64)
    p_nan = calibrate_null_eprocess(all_nan, alpha=1e-2)
    assert math.isfinite(p_nan.psi) and math.isfinite(p_nan.cusum_drift)

    # evaluate_audit_scores with B=0, T=0, and NaN/Inf entries
    res_b0 = evaluate_audit_scores(np.empty((0, 10), dtype=np.float64), p_const)
    assert res_b0["eprocess_flag_rate"] == 0.0
    assert np.asarray(res_b0["max_log_wealth"]).shape == (0,)

    res_t0 = evaluate_audit_scores(np.empty((4, 0), dtype=np.float64), p_const)
    assert np.asarray(res_t0["max_log_wealth"]).shape == (4,)
    assert np.all(np.asarray(res_t0["max_log_wealth"]) == 0.0)

    res_nan = evaluate_audit_scores(noisy, p_const)
    assert math.isfinite(float(res_nan["mean_max_log_wealth"]))  # type: ignore[arg-type]
    assert math.isfinite(float(res_nan["mean_max_cusum"]))  # type: ignore[arg-type]

    # CalibratedEProcessParams.log_wealth_threshold defensive on invalid alpha
    bad_params = CalibratedEProcessParams(0.8, 1.0, 0.0, float("nan"), 0.1, 1.0)
    assert math.isfinite(bad_params.log_wealth_threshold) and bad_params.log_wealth_threshold > 0.0


def test_ecrt_variants_empty_nan_inf_constant_and_linear_bidirectional() -> None:
    # Empty batch & M=0
    e_b0 = model_x_ecrt_evalue(torch.empty((0, 3)), torch.empty((0, 3, 8)))
    assert e_b0.shape == (0, 3)
    e_r0 = model_x_ecrt_evalue(torch.empty((2, 0)), torch.empty((2, 0, 8)))
    assert e_r0.shape == (2, 0)
    e_m0 = model_x_ecrt_evalue(torch.ones((2, 3)), torch.empty((2, 3, 0)))
    assert torch.allclose(e_m0, torch.ones((2, 3)))

    with pytest.raises(ValueError):
        model_x_ecrt_evalue(torch.ones((1, 1)), torch.ones((1, 1, 4)), null_deflation_delta=-0.1)
    with pytest.raises(ValueError):
        model_x_ecrt_evalue(torch.ones((2, 3)), torch.ones((2, 4, 5)))

    # Constant (zero-variance) scores
    c_t = torch.full((4, 2), 3.7, dtype=torch.float64)
    c_cf = torch.full((4, 2, 16), 3.7, dtype=torch.float64)
    assert torch.allclose(model_x_ecrt_evalue(c_t, c_cf), torch.ones((4, 2), dtype=torch.float64))
    assert torch.allclose(
        doubly_robust_ecrt_evalue(c_t, c_cf, action_meta_baseline=c_t),
        torch.ones((4, 2), dtype=torch.float64),
    )
    assert torch.allclose(
        bidirectional_ecrt_evalue(c_t, c_cf), torch.ones((4, 2), dtype=torch.float64)
    )

    # NaN / +Inf / -Inf across all E-CRT variants
    bad_t = torch.tensor([[float("nan"), float("inf"), float("-inf")]], dtype=torch.float64)
    bad_cf = torch.tensor(
        [
            [
                [float("nan"), 1.0, float("inf"), float("-inf")],
                [float("inf"), float("inf"), 0.0, float("nan")],
                [float("-inf"), 0.0, 1.0, 2.0],
            ]
        ],
        dtype=torch.float64,
    )
    bad_meta = torch.tensor([[float("nan"), float("inf"), 1.0]], dtype=torch.float64)

    for is_log in (True, False):
        ev_mx = model_x_ecrt_evalue(bad_t, bad_cf, is_log_score=is_log)
        assert torch.isfinite(ev_mx).all() and (ev_mx >= 0.0).all()
        ev_bi = bidirectional_ecrt_evalue(bad_t, bad_cf, is_log_score=is_log)
        assert torch.isfinite(ev_bi).all() and (ev_bi >= 0.0).all()

    ev_dr = doubly_robust_ecrt_evalue(bad_t, bad_cf, action_meta_baseline=bad_meta)
    assert torch.isfinite(ev_dr).all() and (ev_dr >= 0.0).all()

    # Linear-score (is_log_score=False) bidirectional E-CRT must catch anti-alignment
    g_anti = torch.full((8, 1), 0.01, dtype=torch.float64)
    g_cf = torch.ones((8, 1, 64), dtype=torch.float64)
    ev_lin_bi = bidirectional_ecrt_evalue(g_anti, g_cf, is_log_score=False)
    assert float(ev_lin_bi.mean().item()) > 10.0

    # Rank-based step e-value must NEVER false-positive on NaN true score
    nan_t = torch.tensor([float("nan"), 1.0], dtype=torch.float64)
    cf_lls = torch.full((2, 32), -5.0, dtype=torch.float64)
    ev_rank = ecrt_counterfactual_step_evalue(nan_t, cf_lls, beta=0.5)
    assert torch.isfinite(ev_rank).all()
    assert float(ev_rank[0].item()) == 1.0  # NaN -> neutral, never huge e-value!
    assert float(ev_rank[1].item()) > 2.0  # Valid high score still fires


def test_esr_and_mixture_overflow_safety_over_5000_and_10000_rounds() -> None:
    # 1. R=5,000 and R=10,000 continuous E_r=2.0 would overflow float64 (2^1024 -> inf)
    e_5000 = np.full((2, 5000), 2.0, dtype=np.float64)
    sr_5000 = e_shiryaev_roberts(e_5000)
    mix_5000 = sparse_toggle_mixture_eprocess(e_5000)
    assert np.all(np.isfinite(sr_5000)) and np.all(sr_5000 > 1e100)
    assert np.all(np.isfinite(mix_5000)) and np.all(mix_5000 > 1000.0)

    e_10000 = np.full((1, 10000), 2.0, dtype=np.float64)
    sr_10000 = e_shiryaev_roberts(e_10000)
    assert np.all(np.isfinite(sr_10000)) and sr_10000[0] <= 1e300

    # 2. Classic `inf * 0.0 = NaN` trap: overflow followed by E_r = 0.0!
    trap = np.concatenate([np.full(2000, 2.0), np.array([0.0]), np.full(3000, 2.0)])[None, :]
    sr_trap = e_shiryaev_roberts(trap)
    assert np.all(np.isfinite(sr_trap)) and sr_trap[0] > 1e100

    # 3. Direct parity check of log-space recursion vs linear on moderate sequence
    rng = np.random.default_rng(77)
    row = rng.lognormal(0.0, 0.5, size=50)
    sr_lin = 0.0
    max_sr_lin = 0.0
    for x in row:
        sr_lin = (sr_lin + 1.0) * float(x)
        max_sr_lin = max(max_sr_lin, sr_lin)
    assert math.isclose(_esr_row_logspace(row), max_sr_lin, rel_tol=1e-12)

    # 4. Empty shapes, invalid toggle_grid, NaN/Inf/negative inputs
    assert sparse_toggle_mixture_eprocess(np.empty((0, 10))).shape == (0,)
    assert sparse_toggle_mixture_eprocess(np.empty((3, 0))).shape == (3,)
    assert e_shiryaev_roberts(np.empty((0, 10))).shape == (0,)
    assert e_shiryaev_roberts(np.empty((3, 0))).shape == (3,)

    with pytest.raises(ValueError):
        sparse_toggle_mixture_eprocess(np.ones((2, 5)), toggle_grid=())
    with pytest.raises(ValueError):
        sparse_toggle_mixture_eprocess(np.ones((2, 5)), toggle_grid=(-0.1, 0.5))
    with pytest.raises(ValueError):
        sparse_toggle_mixture_eprocess(np.ones((2, 5)), toggle_grid=(1.5,))

    dirty = np.array([[np.nan, -5.0, np.inf, -np.inf, 0.0, 3.0]], dtype=np.float64)
    assert np.all(np.isfinite(sparse_toggle_mixture_eprocess(dirty)))
    assert np.all(np.isfinite(e_shiryaev_roberts(dirty)))


def test_fleet_ebh_ban_wave_edge_cases() -> None:
    for bad_alpha in (0.0, -1e-3, 1.0, 2.0, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            fleet_ebh_ban_wave(np.array([1.0, 10.0]), fdr_alpha=bad_alpha)

    with pytest.raises(ValueError):
        fleet_ebh_ban_wave(np.ones((2, 2)))

    # Empty
    fl_empty, k_empty = fleet_ebh_ban_wave(np.array([], dtype=np.float64))
    assert fl_empty.shape == (0,) and k_empty == 0

    # All-zero
    fl_zero, k_zero = fleet_ebh_ban_wave(np.zeros(20, dtype=np.float64), fdr_alpha=1e-2)
    assert k_zero == 0 and not np.any(fl_zero)

    # All-NaN must NEVER ban anyone
    fl_nan, k_nan = fleet_ebh_ban_wave(np.full(10, np.nan, dtype=np.float64), fdr_alpha=1e-2)
    assert k_nan == 0 and not np.any(fl_nan)

    # Mixed NaN, -Inf, negative, 0.0, and +Inf: ONLY +Inf account is banned!
    mixed = np.array([np.nan, -100.0, -np.inf, 0.0, np.inf, 1.0], dtype=np.float64)
    fl_mix, k_mix = fleet_ebh_ban_wave(mixed, fdr_alpha=1e-3)
    assert k_mix == 1
    assert fl_mix.tolist() == [False, False, False, False, True, False]


def test_portfolio_betting_match_block_nfa_and_bluff_edge_cases() -> None:
    # vovk_wang_portfolio_eprocess: C=0, R=0, Inf, NaN, bad names
    p_c0 = vovk_wang_portfolio_eprocess(np.empty((0, 10), dtype=np.float64))
    assert p_c0["portfolio_max_log_wealth"] == 0.0 and p_c0["per_channel_log_wealth"] == {}

    p_r0 = vovk_wang_portfolio_eprocess(
        np.empty((3, 0), dtype=np.float64), channel_names=("a", "b", "c")
    )
    assert p_r0["portfolio_max_log_wealth"] == 0.0
    assert p_r0["per_channel_log_wealth"] == {"a": 0.0, "b": 0.0, "c": 0.0}

    with pytest.raises(ValueError):
        vovk_wang_portfolio_eprocess(np.ones((2, 5)), channel_names=("only_one",))

    p_inf = vovk_wang_portfolio_eprocess(
        np.array([[np.inf, 2.0], [np.nan, -1.0]], dtype=np.float64)
    )
    assert math.isfinite(float(p_inf["portfolio_max_log_wealth"]))  # type: ignore[arg-type]

    # adaptive_kernel_betting_eprocess: NaN, Inf, huge E_r, max_bet=0 (lam=0 g*g overflow trap!)
    with pytest.raises(ValueError):
        adaptive_kernel_betting_eprocess(np.ones((1, 4)), max_bet=1.5)
    with pytest.raises(ValueError):
        adaptive_kernel_betting_eprocess(np.ones((1, 4)), step_size=-0.1)

    huge_arr = np.array(
        [[np.nan, np.inf, 1e200, 1e308, -10.0, 0.0, 5.0]], dtype=np.float64
    )
    w_bet = adaptive_kernel_betting_eprocess(huge_arr, max_bet=0.75)
    assert np.all(np.isfinite(w_bet)) and w_bet[0] >= 0.0
    w_zero_bet = adaptive_kernel_betting_eprocess(huge_arr, max_bet=0.0)
    assert np.all(np.isfinite(w_zero_bet)) and w_zero_bet[0] == 0.0

    # match_block_eprocess: empty list, empty match, NaN/Inf/negative rounds
    lw_e, b_e = match_block_eprocess([])
    assert lw_e == 0.0 and b_e.shape == (0,)
    lw_m, b_m = match_block_eprocess(
        [
            np.array([], dtype=np.float64),
            np.array([np.nan, np.nan], dtype=np.float64),
            np.array([np.nan, -5.0, np.inf, 3.0], dtype=np.float64),
        ]
    )
    assert math.isfinite(lw_m) and np.all(np.isfinite(b_m))

    # no_free_advantage_bound
    for bad_a in (0.0, -0.1, 1.0, float("nan")):
        with pytest.raises(ValueError):
            no_free_advantage_bound(10, alpha=bad_a)
    with pytest.raises(ValueError):
        no_free_advantage_bound(10, h_eff=-1.0)
    assert math.isfinite(no_free_advantage_bound(0, alpha=1e-4))

    # physical_bluff_score & causal_bluff_decomposition with NaN/Inf & empty batch
    centers = torch.zeros((4, 3), dtype=torch.float32)
    lb_bad = torch.tensor([[float("nan"), float("-inf"), float("inf"), 0.0]])
    pos_bad = torch.tensor([[float("nan"), 0.0, 0.0]])
    pb = physical_bluff_score(lb_bad, pos_bad, centers)
    assert torch.isfinite(pb).all()
    cb = causal_bluff_decomposition(lb_bad, torch.zeros((1, 4)), pos_bad, centers)
    assert all(torch.isfinite(v).all() for v in cb.values())

    assert physical_bluff_score(torch.empty((0, 4)), torch.empty((0, 3)), centers).shape == (0,)
    with pytest.raises(ValueError):
        physical_bluff_score(torch.zeros((1, 0)), torch.zeros((1, 3)), torch.empty((0, 3)))


# ---------------------------------------------------------------------------
# 2. phantom_probes.py fuzz & boundary tests
# ---------------------------------------------------------------------------


def test_phantom_probes_edge_cases() -> None:
    with pytest.raises(ValueError):
        RandomizedPhantomProbeAuditor(hybrid_probe_weight=1.5)
    with pytest.raises(ValueError):
        RandomizedPhantomProbeAuditor(hybrid_probe_weight=float("nan"))

    auditor = RandomizedPhantomProbeAuditor(hybrid_probe_weight=0.5)
    with pytest.raises(ValueError):
        auditor.select_secret_phantom(np.zeros((1, 10, 3), dtype=np.float32))

    steps, k = 12, 8
    p_pos = np.zeros((steps, 3), dtype=np.float32)
    p_yaw = np.zeros(steps, dtype=np.float32)
    p_pitch = np.zeros(steps, dtype=np.float32)
    cands = np.ones((k, steps, 3), dtype=np.float32) * 300.0
    occ = np.ones(steps, dtype=np.bool_)

    # Out-of-range injected_index (negative AND >= K!)
    for bad_idx in (-1, -5, k, k + 10):
        with pytest.raises(ValueError):
            auditor.score_probe_round(p_pos, p_yaw, p_pitch, cands, occ, bad_idx)

    # Invalid temperature & sharpness
    for bad_temp in (0.0, -1.0, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            auditor.score_probe_round(
                p_pos, p_yaw, p_pitch, cands, occ, 0, temperature=bad_temp
            )
    with pytest.raises(ValueError):
        auditor.score_probe_round(p_pos, p_yaw, p_pitch, cands, occ, 0, sharpness_deg=0.0)

    # All-False occluded_mask -> neutral e_probe == 1.0
    res_false = auditor.score_probe_round(
        p_pos, p_yaw, p_pitch, cands, np.zeros(steps, dtype=np.bool_), 0, passive_evalue=2.0
    )
    assert res_false.probe_evalue == 1.0
    assert math.isclose(res_false.hybrid_evalue, 1.5, rel_tol=1e-9)

    # Negative, NaN, +Inf passive_evalue + NaN player/candidate kinematics
    p_yaw_nan = p_yaw.copy()
    p_yaw_nan[2] = np.nan
    cands_nan = cands.copy()
    cands_nan[1, 3, 0] = np.nan
    for bad_passive in (-5.0, float("nan"), float("inf"), float("-inf")):
        res = auditor.score_probe_round(
            p_pos, p_yaw_nan, p_pitch, cands_nan, occ, 0, passive_evalue=bad_passive
        )
        assert math.isfinite(res.probe_evalue) and res.probe_evalue >= 0.0
        assert math.isfinite(res.hybrid_evalue) and res.hybrid_evalue >= 0.0


# ---------------------------------------------------------------------------
# 3. pipeline.py (including native-disabled 4ch DMA fallback) & visualizer.py
# ---------------------------------------------------------------------------


def test_multimodal_dma_numpy_fallback_parity_and_no_crash_without_native(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    graph = build_synthetic_corridor_arena()
    audio = SteamAudioMapModel.from_navgraph(graph)
    site_a = int(np.argmax(graph.coords[:, 1]))
    site_b = int(np.argmin(graph.coords[:, 1]))
    xi = compute_site_affinity(audio.apsp_dist, site_a, site_b)

    rnd, _ = simulate_lookaway_dma_radar_round(
        graph, audio.apsp_dist, steps=20, is_dma_cheater=True, seed=19
    )
    cfg = MODEL_PRESETS["tiny"]

    # Direct kernel parity when C++ native library is loaded
    if native_available():
        p_pos = rnd.positions[:, 0, :]
        p_nodes = graph.nearest_nodes(p_pos)
        vel_xy = np.hypot(rnd.velocities[:, 0, 0], rnd.velocities[:, 0, 1]).astype(np.float32)
        p_vuln = np.where(rnd.weapon_class[:, 0] >= 3, 1.0, 0.0).astype(np.float32)  # type: ignore[index]
        e_trajs = np.stack([rnd.positions[:, 5, :], rnd.positions[:, 5, :] + 100.0], axis=0)
        e_nodes = np.stack([graph.nearest_nodes(e_trajs[0]), graph.nearest_nodes(e_trajs[1])])
        occ = np.ones(20, dtype=np.bool_)

        s_cpp = dma_multimodal_scores_native(
            p_pos, p_nodes, vel_xy, rnd.yaws_deg[:, 0], rnd.pitches_deg[:, 0], p_vuln,
            e_trajs, e_nodes, occ, site_affinity=xi, apsp_dist=audio.apsp_dist,
            num_nodes=graph.num_nodes, side_sign=1.0,
        )
        assert s_cpp is not None
        s_np = _dma_multimodal_scores_numpy(
            p_pos, p_nodes, vel_xy, rnd.yaws_deg[:, 0], rnd.pitches_deg[:, 0], p_vuln,
            e_trajs, e_nodes, occ, site_affinity=xi, apsp_dist=audio.apsp_dist,
            num_nodes=graph.num_nodes, side_sign=1.0,
        )
        assert np.allclose(s_cpp, s_np, atol=1e-5, rtol=1e-5)

    # End-to-end audit with native DMA scorer disabled (must NOT raise AssertionError!)
    res_native = audit_player_round_ecrt(
        rnd, graph, cfg, player_slot=0, target_enemy_slot=5,
        steam_audio=audio, site_affinity=xi, causal_only=True,
        use_multimodal_dma=True, seed=11,
    )
    monkeypatch.setattr(pipeline_mod, "dma_multimodal_scores_native", lambda *a, **kw: None)
    res_fallback = audit_player_round_ecrt(
        rnd, graph, cfg, player_slot=0, target_enemy_slot=5,
        steam_audio=audio, site_affinity=xi, causal_only=True,
        use_multimodal_dma=True, seed=11,
    )
    assert math.isfinite(res_fallback.round_evalue)
    assert set(res_fallback.channel_evalues) == set(res_native.channel_evalues)
    assert math.isclose(res_fallback.round_evalue, res_native.round_evalue, rel_tol=1e-4)


def test_pipeline_invalid_slots_dead_player_nan_potentials_and_empty_round() -> None:
    graph = build_synthetic_corridor_arena()
    cfg = MODEL_PRESETS["tiny"]
    rnd, _ = simulate_round_on_navgraph(graph, steps=12, esp_strength=0.0, seed=5)

    # Invalid slots
    with pytest.raises(ValueError):
        audit_player_round_ecrt(rnd, graph, cfg, player_slot=-1, target_enemy_slot=5)
    with pytest.raises(ValueError):
        audit_player_round_ecrt(rnd, graph, cfg, player_slot=10, target_enemy_slot=5)
    with pytest.raises(ValueError):
        audit_player_round_ecrt(rnd, graph, cfg, player_slot=0, target_enemy_slot=99)

    # Potentials shape mismatch & occluded_mask shape mismatch
    with pytest.raises(ValueError):
        audit_player_round_ecrt(
            rnd, graph, cfg, player_slot=0, target_enemy_slot=5,
            potentials=np.zeros((12, graph.num_nodes + 3), dtype=np.float64),
        )
    with pytest.raises(ValueError):
        audit_player_round_ecrt(
            rnd, graph, cfg, player_slot=0, target_enemy_slot=5,
            occluded_mask=np.ones(5, dtype=np.bool_),
        )

    # NaN/Inf potentials
    nan_pot = np.full((12, graph.num_nodes), np.nan, dtype=np.float64)
    nan_pot[0, 0] = np.inf
    res_nan_pot = audit_player_round_ecrt(
        rnd, graph, cfg, player_slot=0, target_enemy_slot=5, potentials=nan_pot, seed=3
    )
    assert math.isfinite(res_nan_pot.round_evalue)

    # Dead player all round & all-False occluded_mask
    rnd_dead = CanonicalRound(
        **{**rnd.__dict__, "alive": np.zeros_like(rnd.alive)}
    )
    res_dead = audit_player_round_ecrt(
        rnd_dead, graph, cfg, player_slot=0, target_enemy_slot=5, use_multimodal_dma=True
    )
    assert res_dead.round_evalue == 1.0 and res_dead.occluded_steps == 0

    res_no_occ = audit_player_round_ecrt(
        rnd, graph, cfg, player_slot=0, target_enemy_slot=5,
        occluded_mask=np.zeros(12, dtype=np.bool_), use_multimodal_dma=True,
    )
    assert res_no_occ.round_evalue == 1.0 and res_no_occ.occluded_steps == 0

    # Empty teammate_idx guard (short team_num array) + NaN player kinematics
    pos_nan = rnd.positions.copy()
    pos_nan[1, 0, :] = np.nan
    yaw_nan = rnd.yaws_deg.copy()
    yaw_nan[2, 0] = np.nan
    rnd_corrupt = CanonicalRound(
        **{
            **rnd.__dict__,
            "positions": pos_nan,
            "yaws_deg": yaw_nan,
            "team_num": np.array([], dtype=np.int8),
        }
    )
    res_corrupt = audit_player_round_ecrt(
        rnd_corrupt, graph, cfg, player_slot=0, target_enemy_slot=5, use_multimodal_dma=True
    )
    assert math.isfinite(res_corrupt.round_evalue)

    # Empty round (T == 0)
    rnd_empty = CanonicalRound(
        source_dataset="synthetic",
        match_id="empty",
        round_idx=0,
        map_name=graph.map_name,
        step_hz=8,
        ticks=np.zeros(0, dtype=np.int64),
        positions=np.zeros((0, 10, 3), dtype=np.float32),
        velocities=np.zeros((0, 10, 3), dtype=np.float32),
        yaws_deg=np.zeros((0, 10), dtype=np.float32),
        pitches_deg=np.zeros((0, 10), dtype=np.float32),
        alive=np.zeros((0, 10), dtype=np.bool_),
        team_num=np.array([3, 3, 3, 3, 3, 2, 2, 2, 2, 2], dtype=np.int8),
        flash_duration=np.zeros((0, 10), dtype=np.float32),
        is_walking=np.zeros((0, 10), dtype=np.bool_),
        is_firing=np.zeros((0, 10), dtype=np.bool_),
        is_footstep=np.zeros((0, 10), dtype=np.bool_),
        smoke_centers=[],
    )
    res_t0 = audit_player_round_ecrt(
        rnd_empty, graph, cfg, player_slot=0, target_enemy_slot=5, use_multimodal_dma=True
    )
    assert res_t0.round_evalue == 1.0 and res_t0.counterfactual_xyz.shape == (16, 0, 3)


def test_export_forensic_round_bundle_empty_and_nan_strict_json(tmp_path: Path) -> None:
    graph = build_synthetic_corridor_arena()

    # T == 0 empty trajectories + NaN scalar fields -> strict JSON with zero RuntimeWarnings
    out_empty = tmp_path / "empty_bundle.json"
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        export_forensic_round_bundle(
            out_empty,
            graph=graph,
            player_xyz=np.zeros((0, 3), dtype=np.float32),
            true_enemy_xyz=np.zeros((0, 3), dtype=np.float32),
            counterfactual_xyz=np.zeros((8, 0, 3), dtype=np.float32),
            round_evalue=float("nan"),
            cum_log_wealth=float("inf"),
            metadata={"bad": float("nan")},
        )
    parsed_empty = _strict_json_loads(out_empty.read_text(encoding="utf-8"))
    assert isinstance(parsed_empty, dict)
    assert parsed_empty["round_evalue"] == 1.0
    assert parsed_empty["player_xy_mean"] == [0.0, 0.0]
    assert parsed_empty["true_enemy_xy"] == []
    assert parsed_empty["counterfactual_xy_mean"] == []

    # M == 0 counterfactuals (T > 0) and NaN/Inf trajectories
    out_m0 = tmp_path / "m0_bundle.json"
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        export_forensic_round_bundle(
            out_m0,
            graph=graph,
            player_xyz=np.zeros((4, 3), dtype=np.float32),
            true_enemy_xyz=np.ones((4, 3), dtype=np.float32),
            counterfactual_xyz=np.zeros((0, 4, 3), dtype=np.float32),
            round_evalue=1.5,
            cum_log_wealth=0.4,
        )
    parsed_m0 = _strict_json_loads(out_m0.read_text(encoding="utf-8"))
    assert isinstance(parsed_m0, dict)
    assert parsed_m0["counterfactual_xy_mean"] == [[0.0, 0.0]] * 4
    assert parsed_m0["counterfactual_xy_std"] == [[0.0, 0.0]] * 4

    out_nan = tmp_path / "nan_bundle.json"
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        export_forensic_round_bundle(
            out_nan,
            graph=graph,
            player_xyz=np.full((4, 3), np.nan, dtype=np.float32),
            true_enemy_xyz=np.array(
                [[np.nan, np.inf, 0.0], [1.0, -np.inf, 0.0]], dtype=np.float32
            ),
            counterfactual_xyz=np.full((3, 2, 3), np.nan, dtype=np.float32),
            round_evalue=-3.0,
            cum_log_wealth=float("nan"),
        )
    parsed_nan = _strict_json_loads(out_nan.read_text(encoding="utf-8"))
    assert isinstance(parsed_nan, dict)
    assert parsed_nan["round_evalue"] == 0.0
    assert parsed_nan["cum_log_wealth"] == 0.0


# ---------------------------------------------------------------------------
# 4. CLI argument validation tests
# ---------------------------------------------------------------------------


def test_cli_rejects_nonpositive_rounds_and_steps() -> None:
    with pytest.raises(ValueError):
        _cmd_nav_audit_demo(argparse.Namespace(rounds=0))
    with pytest.raises(ValueError):
        _cmd_benchmark_v2(argparse.Namespace(rounds=-2))
    with pytest.raises(ValueError):
        _cmd_smoke_train(argparse.Namespace(preset="tiny", steps=0))
