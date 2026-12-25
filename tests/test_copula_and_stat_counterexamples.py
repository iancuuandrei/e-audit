"""Adversarial Non-Tautological Statistical & Power Gate Tests (GPT-6.3 & Opus 5.6)."""

from __future__ import annotations

import itertools
import math

import numpy as np
import torch

from e_audit.cli import build_synthetic_smoke_arena, simulate_synthetic_smoke_round
from e_audit.config import MODEL_PRESETS
from e_audit.data.schema import (
    VALID_ALIVE,
    VALID_POS,
    VALID_TEAM,
    VALID_VEL,
    VALID_VIEW,
    VALID_WEAPON,
    CanonicalRound,
)
from e_audit.eval.audit import audit_round_path_a
from e_audit.eval.copula_evalues import (
    angle_to_compass_sector,
    bidirectional_ecrt_evalue,
    clopper_pearson_upper,
    contemporaneous_portfolio_eprocess,
    copula_decision_evalue,
    extract_prospective_decisions,
    fixed_budget_round_evalue,
    match_marginal_mean_evalue,
    model_x_ecrt_evalue,
    plain_ebh_ban_wave,
    sharp_tv_deflation_factor,
    sinkhorn_double_normalize,
    sparse_toggle_wealth_trajectories,
    split_conformal_pvalues,
    temporal_gcm_statistic,
)
from e_audit.models.action_nuisance import (
    build_clearing_interaction_matrix,
    build_readiness_interaction_matrix,
    build_rotation_interaction_matrices,
    build_utility_interaction_matrix,
    build_world_aim_interaction_matrix,
)
from e_audit.physics.maps import build_grid_map_context


def test_sinkhorn_double_norm_zero_support_and_exact_product_error_identity() -> None:
    """GPT P0.3 Counterexample + Theorem 1 exact product-error identity + 2D API shape."""
    # 1. Exact GPT P0.3 zero-support counterexample (old code returned E_0 = 1.5625, err = 0.0!)
    g_rdy = np.array([[1.0, 4.0], [4.0, 1.0]], dtype=np.float64)
    p_hat = np.array([1.0, 0.0], dtype=np.float64)
    p_true = np.array([0.0, 1.0], dtype=np.float64)
    q_true = np.array([0.5, 0.5], dtype=np.float64)

    for use_native in (True, False):
        h, err = sinkhorn_double_normalize(
            g_rdy, p_hat, q_true, max_iters=80, tol=1e-11, use_native=use_native
        )
        assert float(err[0]) < 1e-10
        e_tab = 0.5 + 0.5 * h
        exp_e = float(p_true @ e_tab @ q_true)
        assert abs(exp_e - 1.0) < 1e-10, f"Zero-support DR failed (native={use_native}): {exp_e}"

        # Symmetric zero-support on q_hat=(1, 0), q=(0, 1), p=p_hat=(0.5, 0.5)
        h_q, err_q = sinkhorn_double_normalize(
            g_rdy, q_true, p_hat, max_iters=80, tol=1e-11, use_native=use_native
        )
        assert float(err_q[0]) < 1e-10
        assert abs(float(q_true @ (0.5 + 0.5 * h_q) @ p_true) - 1.0) < 1e-10

        # Both zero-support cell (p_hat[1]=0, q_hat[1]=0) receives neutral H[1, 1] == 1.0
        h_both, err_both = sinkhorn_double_normalize(
            g_rdy, p_hat, p_hat, max_iters=80, tol=1e-11, use_native=use_native
        )
        assert float(err_both[0]) < 1e-10
        assert abs(float(h_both[1, 1]) - 1.0) < 1e-10

    # 2. Positive-support Theorem 1 exact product-error identity across shapes
    rng = np.random.default_rng(123)
    for j_dim, l_dim in ((12, 12), (2, 6), (8, 8)):
        g = (
            build_world_aim_interaction_matrix(j_dim)
            if j_dim == l_dim == 12
            else (
                build_readiness_interaction_matrix(l_dim)
                if j_dim == 2
                else rng.uniform(0.5, 5.0, (j_dim, l_dim))
            )
        )
        p_t = rng.dirichlet(np.ones(j_dim))
        q_t = rng.dirichlet(np.ones(l_dim))
        p_h = rng.dirichlet(np.ones(j_dim))
        q_h = rng.dirichlet(np.ones(l_dim))

        h_cpp, err_cpp = sinkhorn_double_normalize(
            g, p_h, q_h, max_iters=80, tol=1e-10, use_native=True
        )
        h_py, err_py = sinkhorn_double_normalize(
            g, p_h, q_h, max_iters=80, tol=1e-10, use_native=False
        )
        assert float(err_cpp[0]) < 1e-8 and float(err_py[0]) < 1e-8
        assert np.allclose(h_cpp, h_py, atol=1e-7)

        lam = 0.6
        expected_e = float(p_t @ ((1.0 - lam) + lam * h_cpp) @ q_t)
        rhs = lam * float((p_t - p_h) @ (h_cpp - np.ones_like(h_cpp)) @ (q_t - q_h))
        assert abs((expected_e - 1.0) - rhs) < 1e-9

    # 3. GPT P2 & R2 P2: 2D (J, L) API shape + tiny-G 1e-19 C++/NumPy parity!
    e_single, err_single = copula_decision_evalue(
        np.array([0]), np.array([1]), g_rdy, np.array([0.5, 0.5]), np.array([0.5, 0.5])
    )
    assert e_single.shape == (1,) and float(err_single[0]) < 1e-10

    g_tiny = 1e-19 * np.array([[100.0, 1.0], [1.0, 100.0]], dtype=np.float64)
    u2 = np.array([0.5, 0.5], dtype=np.float64)
    ht_cpp, et_cpp = sinkhorn_double_normalize(g_tiny, u2, u2, use_native=True)
    ht_py, et_py = sinkhorn_double_normalize(g_tiny, u2, u2, use_native=False)
    assert float(et_cpp[0]) < 1e-10 and float(et_py[0]) < 1e-10
    assert np.allclose(ht_cpp, ht_py, atol=1e-9)


def test_fixed_budget_round_evalue_passes_random_count_and_stopping_counterexamples() -> None:
    """GPT P0.2 (1.075 -> 1.0) & Opus P1 #5 (1.103 -> 1.0) exact random-stopping tests!"""
    # 1. GPT P0.2 exact 2-step knife/switch counterexample (4 equiprobable worlds)
    # Stay -> 0.7 (keeps knife -> eligible at step 2); Switch -> 1.3 (drops knife -> step 2 stops)
    worlds = [
        np.array([0.7, 0.7]),  # Stay, Stay (2 decisions)
        np.array([0.7, 1.3]),  # Stay, Switch (2 decisions)
        np.array([1.3]),  # Switch -> stopped (1 decision)
        np.array([1.3]),  # Switch -> stopped (1 decision)
    ]
    naive_mean = sum(float(np.mean(w)) for w in worlds) / 4.0
    assert abs(naive_mean - 1.075) < 1e-12  # Confirm naive average WAS biased!
    fixed_mean = sum(fixed_budget_round_evalue(w, budget=2) for w in worlds) / 4.0
    assert abs(fixed_mean - 1.0) < 1e-12

    # 2. Opus P1 #5 exact random-stopping counterexample: round ends on first aligned turn (p=0.25)
    # E_aligned = 2.0 (prob 0.25 -> stops immediately), E_unaligned = 2/3 (prob 0.75 -> continues)
    # Exact analytical expectation of fixed_budget(budget=20) over all stopping times T in 1..20!
    budget = 20
    exp_fixed = 0.0
    exp_naive = 0.0
    p_stop = 0.25
    e_hit = 2.0
    e_miss = (1.0 - p_stop * e_hit) / (1.0 - p_stop)  # Exact E_0[E_t] = 1.0!
    for t_stop in range(1, budget + 1):
        prob = ((1.0 - p_stop) ** (t_stop - 1)) * p_stop
        seq = np.array([e_miss] * (t_stop - 1) + [e_hit], dtype=np.float64)
        exp_fixed += prob * fixed_budget_round_evalue(seq, budget=budget)
        exp_naive += prob * float(np.mean(seq))
    # Never stopped in 20 steps
    prob_never = (1.0 - p_stop) ** budget
    seq_never = np.full(budget, e_miss, dtype=np.float64)
    exp_fixed += prob_never * fixed_budget_round_evalue(seq_never, budget=budget)
    exp_naive += prob_never * float(np.mean(seq_never))

    assert exp_naive > 1.08  # Naive mean inflated!
    assert abs(exp_fixed - 1.0) < 1e-12

    # 3. Double robustness under within-round autocorrelation (X_1 == X_2)
    g = build_world_aim_interaction_matrix(6)
    p_true = np.array([0.4, 0.2, 0.1, 0.1, 0.1, 0.1], dtype=np.float64)
    p_hat = np.full(6, 1.0 / 6.0, dtype=np.float64)
    q_true = np.array([0.5, 0.2, 0.1, 0.1, 0.05, 0.05], dtype=np.float64)
    h, _ = sinkhorn_double_normalize(g, p_hat, q_true, max_iters=80, tol=1e-11)
    c_x = p_true @ h
    assert abs(float(q_true @ c_x) - 1.0) < 1e-10
    assert float(q_true @ (c_x * c_x)) > 1.0 + 1e-4


def _build_gpt_p01_round(
    *,
    p_yaw_t0: float,
    p_yaw_t1: float,
    p_pitch_t1: float,
    p_wc_t0: int,
    p_wc_t1: int,
    enemy_xyz_t0: tuple[float, float, float],
    enemy_xyz_t1: tuple[float, float, float],
) -> CanonicalRound:
    steps = 2
    n_p = 10
    pos = np.full((steps, n_p, 3), np.nan, dtype=np.float32)
    pos[:, 0, :] = [0.0, 0.0, 0.0]
    pos[0, 5, :] = enemy_xyz_t0
    pos[1, 5, :] = enemy_xyz_t1
    vel = np.zeros((steps, n_p, 3), dtype=np.float32)
    yaw = np.zeros((steps, n_p), dtype=np.float32)
    yaw[0, 0] = p_yaw_t0
    yaw[1, 0] = p_yaw_t1
    pitch = np.zeros((steps, n_p), dtype=np.float32)
    pitch[1, 0] = p_pitch_t1
    alive = np.zeros((steps, n_p), dtype=np.bool_)
    alive[:, 0] = True
    alive[:, 5] = True
    team = np.zeros((steps, n_p), dtype=np.int8)
    team[:, :5] = 3
    team[:, 5:] = 2
    wc = np.ones((steps, n_p), dtype=np.int8)
    wc[0, 0] = p_wc_t0
    wc[1, 0] = p_wc_t1
    vbits = np.full(
        (steps, n_p),
        VALID_POS | VALID_VIEW | VALID_VEL | VALID_ALIVE | VALID_TEAM | VALID_WEAPON,
        dtype=np.uint32,
    )
    return CanonicalRound(
        source_dataset="counterexample",
        match_id="p01_ce",
        round_idx=1,
        map_name="open_grid",
        step_hz=4,
        ticks=np.array([64, 80], dtype=np.int64),
        dt_ticks=np.array([0, 16], dtype=np.int16),
        positions=pos,
        velocities=vel,
        yaws_deg=yaw,
        pitches_deg=pitch,
        alive=alive,
        team_num=team,
        valid_bits=vbits,
        grounded=np.ones((steps, n_p), dtype=np.bool_),
        duck_amount=np.zeros((steps, n_p), dtype=np.float32),
        is_walking=np.zeros((steps, n_p), dtype=np.bool_),
        is_scoped=np.zeros((steps, n_p), dtype=np.bool_),
        is_reloading=np.zeros((steps, n_p), dtype=np.bool_),
        weapon_id=np.full((steps, n_p), 7, dtype=np.int32),
        weapon_class=wc,
        is_silenced=np.zeros((steps, n_p), dtype=np.bool_),
        firearm_fired=np.zeros((steps, n_p), dtype=np.bool_),
        button_fire_held=np.zeros((steps, n_p), dtype=np.bool_),
        footstep_count=np.zeros((steps, n_p), dtype=np.uint8),
        footstep_source_observed=False,
        flash_duration_total=np.zeros((steps, n_p), dtype=np.float32),
        flash_elapsed_sec=np.full((steps, n_p), 99.0, dtype=np.float32),
        has_bomb=np.zeros((steps, n_p), dtype=np.bool_),
        health=np.full((steps, n_p), 100, dtype=np.int16),
        armor=np.full((steps, n_p), 100, dtype=np.int16),
        equipment_value=np.full((steps, n_p), 4200, dtype=np.int32),
        bomb_planted=np.zeros(steps, dtype=np.bool_),
        bomb_site=np.full(steps, -1, dtype=np.int8),
        bomb_xyz=np.full((steps, 3), np.nan, dtype=np.float32),
        roster_ids=tuple(f"p{i}" for i in range(n_p)),
    )


def test_gpt_p01_both_end_to_end_visibility_counterexamples() -> None:
    """Execute BOTH GPT-6.3 P0.1 selection-bias counterexamples end-to-end via `audit_round_path_a`!

    Before fix: Channel 0 returned E_0 = 1.107275 and Channel 1 returned E_0 = 1.150000!
    After strict `<= t - 1` cutoff: BOTH MUST return exact E_0 == 1.000000!
    """
    arena = build_grid_map_context(8, 8, spacing_units=128.0)
    cfg = MODEL_PRESETS["tiny"]

    # Channel 0 counterexample: at t=0 player faces 180 deg (enemy at +-20 deg is occluded at t=0),
    # at t=1 player independently chooses yaw in {-30, +30} (pitch coupled to yaw) and enemy sits
    # independently at azimuth {-30, +30} (elevation coupled so matching yaw sees enemy at t=1).
    s_neg = angle_to_compass_sector(-30.0, cfg.num_action_bins)
    s_pos = angle_to_compass_sector(30.0, cfg.num_action_bins)
    p_true_aim = np.zeros((2, cfg.num_action_bins), dtype=np.float64)
    p_true_aim[:, s_neg] = 0.5
    p_true_aim[:, s_pos] = 0.5
    q_true_aim = p_true_aim.copy()

    ch0_es: list[float] = []
    for y1, p1 in ((-30.0, -35.0), (30.0, 35.0)):
        for az, ez in ((-30.0, 450.0), (30.0, -350.0)):
            rad = math.radians(az)
            ex, ey = 400.0 * math.cos(rad), 400.0 * math.sin(rad)
            rnd = _build_gpt_p01_round(
                p_yaw_t0=180.0,  # Looking away at t=0 -> enemy strictly occluded at cutoff t-1!
                p_yaw_t1=y1,
                p_pitch_t1=p1,
                p_wc_t0=1,
                p_wc_t1=1,
                enemy_xyz_t0=(ex, ey, ez),
                enemy_xyz_t1=(ex, ey, ez),
            )
            sums, _ = audit_round_path_a(
                rnd,
                arena,
                cfg,
                observer_team=3,
                p_aim_prior=p_true_aim,
                q_sector_prior=q_true_aim,
                run_ffbs_ecrt_comparator=False,
            )
            ch0_es.append(sums[0].copula_aim_evalue)
    assert abs(float(np.mean(ch0_es)) - 1.0) < 1e-9, f"Channel 0 selection bias: {ch0_es}"

    # Channel 1 counterexample: at t=0 player holds knife facing +90 deg (enemies at +-x occluded!),
    # at t=1 player flips fair coin to switch to rifle (and couples yaw[1] to switch decision),
    # while enemy is independently at (-300, 0) [near] or (+2100, 0) [far]!
    p_true_rdy = np.full((2, 2), 0.5, dtype=np.float64)
    q_true_rdy = np.zeros((2, 6), dtype=np.float64)
    q_true_rdy[:, 0] = 0.5  # 300 HU -> bin 0
    q_true_rdy[:, 5] = 0.5  # 2100 HU -> bin 5

    ch1_es: list[float] = []
    for sw, y1 in ((3, 180.0), (1, 0.0)):
        for ex in (-300.0, 2100.0):
            rnd = _build_gpt_p01_round(
                p_yaw_t0=90.0,  # Both (-300,0) and (+2100,0) are behind/outside FOV at t=0!
                p_yaw_t1=y1,
                p_pitch_t1=0.0,
                p_wc_t0=3,
                p_wc_t1=sw,
                enemy_xyz_t0=(ex, 0.0, 0.0),
                enemy_xyz_t1=(ex, 0.0, 0.0),
            )
            sums, _ = audit_round_path_a(
                rnd,
                arena,
                cfg,
                observer_team=3,
                p_readiness_prior=p_true_rdy,
                q_dist_prior=q_true_rdy,
                run_ffbs_ecrt_comparator=False,
            )
            ch1_es.append(sums[0].copula_readiness_evalue)
    assert abs(float(np.mean(ch1_es)) - 1.0) < 1e-9, f"Channel 1 selection bias: {ch1_es}"


def test_opus_p05_locked_esp_cheat_injection_power_gate() -> None:
    """Opus R1 P0.5 & R2 P0 Power Gate: late-round (>15s) 0.5-deg locked ESP MUST be flagged!"""
    cfg = MODEL_PRESETS["tiny"]
    arena = build_synthetic_smoke_arena()
    thr = math.log(20.0)  # alpha = 0.05 (2.996 nats)
    n_players = 4
    n_rounds = 18

    clean_flags = 0
    esp_late_flags = 0
    clean_aim_es: list[float] = []
    esp_late_es: list[float] = []

    for pid in range(n_players):
        c_seq: list[float] = []
        e_seq: list[float] = []
        for r in range(n_rounds):
            # 160-step round (40s at 4 Hz): first 60 steps (15s) are CLEAN; ESP activates ONLY at
            # steps 60..159 (100% invisible under old B=48 budget!)
            rc = simulate_synthetic_smoke_round(
                arena, steps=160, esp_tracking=False, seed=1000 + pid * 50 + r
            )
            sc, _ = audit_round_path_a(
                rc, arena, cfg, observer_team=3, run_ffbs_ecrt_comparator=False, seed=10 + r
            )
            c_seq.append(sc[0].copula_aim_evalue)
            clean_aim_es.append(sc[0].copula_aim_evalue)

            re = simulate_synthetic_smoke_round(
                arena, steps=160, esp_tracking=False, seed=2000 + pid * 50 + r
            )
            rng = np.random.default_rng(3000 + pid * 50 + r)
            for t in range(60, re.num_steps):
                rel = re.positions[t, 5:, :2] - re.positions[t, 0, :2]
                nearest = int(np.argmin(np.hypot(rel[:, 0], rel[:, 1])))
                ty = math.degrees(math.atan2(float(rel[nearest, 1]), float(rel[nearest, 0])))
                re.yaws_deg[t, 0] = float(ty + rng.normal(0.0, 0.5))
            se, _ = audit_round_path_a(
                re, arena, cfg, observer_team=3, run_ffbs_ecrt_comparator=False, seed=10 + r
            )
            e_seq.append(se[0].copula_aim_evalue)
            esp_late_es.append(se[0].copula_aim_evalue)

        c_port = contemporaneous_portfolio_eprocess(np.asarray([c_seq]), channel_names=("aim",))
        e_port = contemporaneous_portfolio_eprocess(np.asarray([e_seq]), channel_names=("aim",))
        if float(c_port["portfolio_max_log_wealth"]) >= thr:
            clean_flags += 1
        if float(e_port["portfolio_max_log_wealth"]) >= thr:
            esp_late_flags += 1

    assert clean_flags == 0, f"Clean false positive(s): {clean_flags}/{n_players}"
    assert esp_late_flags == n_players, (
        f"Late-round (>15s) locked ESP power gate failed: {esp_late_flags}/{n_players} flagged "
        f"(mean late ESP E={np.mean(esp_late_es):.3f}, mean clean E={np.mean(clean_aim_es):.3f})"
    )


def test_non_tautological_3state_tv_extremal_enumeration() -> None:
    """Exhaustively enumerate the actual 3-state (P, Q^M) expectation (NOT formula/formula!)."""
    # States: 0 (min score), 1 (mid score), 2 (spike score).
    # P puts (0, 1-delta, delta); Q puts (delta, 1-delta, 0) -> TV(P, Q) = delta!
    # With g = [1e-12, 1.0, 1e12], exact E_{P, Q^M}[E_CRT] approaches 1 + (M+1)*delta - delta^(M+1)!
    scores = np.array([-30.0, 0.0, 30.0], dtype=np.float64)
    for m, delta in ((1, 0.1), (2, 0.1), (3, 0.08)):
        p_probs = np.array([0.0, 1.0 - delta, delta], dtype=np.float64)
        q_probs = np.array([delta, 1.0 - delta, 0.0], dtype=np.float64)
        assert abs(0.5 * float(np.sum(np.abs(p_probs - q_probs))) - delta) < 1e-12

        exact_raw_exp = 0.0
        for s_true in range(3):
            if p_probs[s_true] == 0.0:
                continue
            for cf_tuple in itertools.product(range(3), repeat=m):
                prob = float(p_probs[s_true])
                for s_c in cf_tuple:
                    prob *= float(q_probs[s_c])
                if prob == 0.0:
                    continue
                cf_sc = torch.from_numpy(scores[list(cf_tuple)])
                raw_e = float(
                    model_x_ecrt_evalue(
                        torch.tensor(float(scores[s_true]), dtype=torch.float64),
                        cf_sc,
                        null_deflation_delta=0.0,
                    ).item()
                )
                exact_raw_exp += prob * raw_e

        defl = sharp_tv_deflation_factor(m, delta)
        assert exact_raw_exp / defl <= 1.0 + 1e-9
        assert abs(exact_raw_exp - defl) < 1e-6  # Sharpness verified by enumeration!
        assert exact_raw_exp / (1.0 + m * delta) > 1.0 + 1e-4  # Old formula was invalid!


def test_gpt_p04_marginal_match_evalue_toggle_uniform_prior_and_gcm_psd_guard() -> None:
    """Verify GPT P0.4 marginal match e-value, uniform toggle prior (1.38), e-BH & Bartlett GCM."""
    # 1. GPT P0.4: persistent hidden binary state across 34 rounds -> marginal mean stays exact 1.0!
    e_high = match_marginal_mean_evalue(np.full(34, 1.3, dtype=np.float64))
    e_low = match_marginal_mean_evalue(np.full(34, 0.7, dtype=np.float64))
    assert abs(0.5 * (e_high + e_low) - 1.0) < 1e-12

    # 2. GPT P2: uniform toggle prior (1/5 over {0.05..1.0}) on E=[2.0] -> exact 1.38!
    for use_native in (True, False):
        _, max_lw, term_e = sparse_toggle_wealth_trajectories(
            np.array([[2.0]], dtype=np.float64), use_native=use_native
        )
        assert abs(float(term_e[0]) - 1.38) < 1e-12
        assert abs(math.exp(float(max_lw[0])) - 1.38) < 1e-12

    # 3. Exact zero-factor handling: E_r = 0 at rho = 1 -> log_w == -inf
    traj, max_lw0, term0 = sparse_toggle_wealth_trajectories(
        np.array([[2.0, 0.0, 5.0]], dtype=np.float64), toggle_grid=(1.0,), use_native=True
    )
    assert math.isinf(float(traj[0, 1])) and float(traj[0, 1]) < 0.0
    assert float(term0[0]) == 0.0 and abs(float(max_lw0[0]) - math.log(2.0)) < 1e-12

    # 4. Contemporaneous portfolio vs running-max average counterexample
    ch = np.array([[14.0, 0.0], [2.0, 3.5]], dtype=np.float64)
    port = contemporaneous_portfolio_eprocess(ch, toggle_grid=(1.0,))
    assert abs(math.exp(float(port["portfolio_max_log_wealth"])) - 8.0) < 1e-9

    # 5. Plain e-BH + Clopper-Pearson + split-conformal contamination
    flags1, k1 = plain_ebh_ban_wave(np.array([30.0, 15.0], dtype=np.float64), fdr_alpha=0.05)
    assert k1 == 0 and not np.any(flags1)
    assert abs(clopper_pearson_upper(0, 318) - 0.009376) < 1e-4
    cal = np.linspace(0.0, 1.0, 99)
    p_contam = split_conformal_pvalues(cal, np.array([2.0]), contamination_upper_bound=0.247)
    assert abs(float(p_contam[0]) - (0.01 / 0.753)) < 1e-12

    # 6. GPT P1 #7: short sequence `[1, 0]` MUST NOT give z = 707,106!
    gcm_short = temporal_gcm_statistic(
        np.array([[1.0], [0.0]]), np.zeros((2, 1)), np.ones((2, 1)), np.zeros((2, 1))
    )
    assert gcm_short.z_statistic == 0.0
    rng = np.random.default_rng(9)
    y = rng.normal(size=(100, 4))
    x = y + rng.normal(scale=0.5, size=(100, 4))
    assert temporal_gcm_statistic(y, np.zeros_like(y), x, np.zeros_like(x)).z_statistic > 5.0

    # 7. FP64 E-CRT stability
    t_s = torch.tensor([50.0], dtype=torch.float16)
    cf_s = torch.full((1, 64), -50.0, dtype=torch.float16)
    e_val = model_x_ecrt_evalue(t_s, cf_s, is_log_score=True)
    assert e_val.dtype == torch.float64 and abs(float(e_val.item()) - 65.0) < 1e-9
    assert abs(float(bidirectional_ecrt_evalue(t_s, cf_s, is_log_score=True).item()) - 32.5) < 1e-9


def test_prospective_decisions_weapon_validity_guard_and_zero_hold_blindspot() -> None:
    """Missing weapon (VALID_WEAPON=0) MUST NOT create a fake readiness switch; 12 sectors live."""
    steps = 6
    p_xyz = np.zeros((steps, 3), dtype=np.float32)
    p_yaw = np.zeros(steps, dtype=np.float32)  # Locked on enemy at +X!
    p_al = np.ones(steps, dtype=np.bool_)
    p_wc = np.array([-1, 1, 3, 1, 1, 1], dtype=np.int8)  # t=0 unknown, t=2 knife -> t=3 rifle
    p_rel = np.zeros(steps, dtype=np.bool_)
    p_vb = np.array(
        [VALID_POS | VALID_VIEW] + [VALID_POS | VALID_VIEW | VALID_WEAPON] * 5, dtype=np.uint32
    )
    e_xyz = np.full((steps, 5, 3), np.nan, dtype=np.float32)
    e_xyz[:, 0, :] = [400.0, 0.0, 0.0]
    e_al = np.zeros((steps, 5), dtype=np.bool_)
    e_al[:, 0] = True
    occ = np.ones((steps, 5), dtype=np.bool_)

    dec = extract_prospective_decisions(
        p_xyz, p_yaw, p_al, p_wc, p_rel, e_xyz, e_al, occ, player_valid_bits=p_vb
    )
    assert dec.aim_step_indices.shape[0] == steps - 1
    assert np.array_equal(dec.aim_action_bins, dec.aim_enemy_bins)  # Locked aim matches sector!
    # t=1 skipped (missing weapon at t=0); only t=3 is a genuine knife->rifle readiness transition!
    assert dec.readiness_step_indices.tolist() == [3]
    assert dec.readiness_action_bins.tolist() == [1]


def test_macro_channels_strict_causality_null_validity_and_closet_cheat_power() -> None:
    """Verify strict <= t-1 causality, exact E_0 == 1 null & power on pure macro closet cheats!"""
    # 1. Exact Sinkhorn null calibration (E_0 == 1.000000) across rotation, clearing & utility
    g_rot_t, g_rot_a = build_rotation_interaction_matrices(8)
    g_clr = build_clearing_interaction_matrix()
    g_utl = build_utility_interaction_matrix(12)

    rng_n = np.random.default_rng(77)
    for g_mat in (g_rot_t, g_rot_a, g_clr, g_utl):
        j_dim, l_dim = g_mat.shape
        p_vec = rng_n.dirichlet(np.ones(j_dim))
        q_vec = rng_n.dirichlet(np.ones(l_dim))
        h_mat, err = sinkhorn_double_normalize(g_mat, p_vec, q_vec, max_iters=80, tol=1e-10)
        assert float(err[0]) < 1e-8
        exact_mean = float(p_vec @ h_mat @ q_vec)
        assert abs(exact_mean - 1.0) < 1e-9, f"Null violated for {g_mat.shape}: {exact_mean}"

    # 2. Strict <= t-1 causality for ALL 5 channels at cut step `t_cut = 5`:
    #    Perturbing `yaw[5]`, `vel[5]`, `weapon[5]`, `utility_thrown[5]` MUST NOT alter eligibility
    #    or hidden enemy targets at `<= 5`!
    steps = 12
    p_xyz = np.zeros((steps, 3), dtype=np.float32)
    p_vel = np.tile(np.array([150.0, 0.0, 0.0], dtype=np.float32), (steps, 1))
    p_yaw = np.zeros(steps, dtype=np.float32)
    p_al = np.ones(steps, dtype=np.bool_)
    p_wc = np.full(steps, 1, dtype=np.int8)
    p_wc[4] = 4  # grenade in hand at t=4 -> utility eligible at t=5
    p_rel = np.zeros(steps, dtype=np.bool_)
    p_utl = np.zeros(steps, dtype=np.bool_)
    p_utl[5] = True
    e_xyz = np.full((steps, 5, 3), np.nan, dtype=np.float32)
    e_xyz[:, 0, :] = [500.0, 100.0, 0.0]
    e_xyz[:, 1, :] = [450.0, -50.0, 0.0]
    e_al = np.zeros((steps, 5), dtype=np.bool_)
    e_al[:, :2] = True
    occ = np.ones((steps, 5), dtype=np.bool_)

    d_base = extract_prospective_decisions(
        p_xyz, p_yaw, p_al, p_wc, p_rel, e_xyz, e_al, occ,
        player_vel_xyz=p_vel, player_utility_thrown=p_utl,
    )
    p_yaw2 = p_yaw.copy()
    p_yaw2[5] = 135.0
    p_vel2 = p_vel.copy()
    p_vel2[5] = [-200.0, 180.0, 0.0]
    p_wc2 = p_wc.copy()
    p_wc2[5] = 3
    p_utl2 = p_utl.copy()
    p_utl2[5] = False
    # GPT R3 P1 survival-feedback test: ALSO kill & teleport enemy at t=5!
    # Hidden target X_t MUST stay frozen strictly at cutoff t-1 (zero outcome feedback!).
    e_al2 = e_al.copy()
    e_al2[5, 0] = False
    e_xyz2 = e_xyz.copy()
    e_xyz2[5, 0] = [-1500.0, -1500.0, 0.0]
    e_xyz2[5, 1] = [-1500.0, 1500.0, 0.0]
    d_pert = extract_prospective_decisions(
        p_xyz,
        p_yaw2,
        p_al,
        p_wc2,
        p_rel,
        e_xyz2,
        e_al2,
        occ,
        player_vel_xyz=p_vel2,
        player_utility_thrown=p_utl2,
    )
    for attr_s, attr_e in (
        ("aim_step_indices", "aim_enemy_bins"),
        ("readiness_step_indices", "readiness_enemy_bins"),
        ("rotation_step_indices", "rotation_enemy_bins"),
        ("clearing_step_indices", "clearing_enemy_bins"),
        ("utility_step_indices", "utility_enemy_bins"),
    ):
        s1, e1 = getattr(d_base, attr_s), getattr(d_base, attr_e)
        s2, e2 = getattr(d_pert, attr_s), getattr(d_pert, attr_e)
        m1 = s1 <= 5
        m2 = s2 <= 5
        assert np.array_equal(s1[m1], s2[m2]), f"Eligibility leaked at t=5 for {attr_s}!"
        assert np.array_equal(e1[m1], e2[m2]), f"Hidden target leaked at t=5 for {attr_e}!"

    # 3. Pure Macro Closet Cheaters (100% CLEAN/RANDOM AIM — zero wallhack crosshair tracking!):
    cfg = MODEL_PRESETS["tiny"]
    arena = build_synthetic_smoke_arena()
    thr = math.log(20.0)
    n_rounds = 18

    # 3a. Pure 2D Radar Rotation Cheaters (aim is 100% CLEAN/random — tests BOTH rotate-toward
    #     on CT AND stack-dodging rotate-away on T via separate wealth processes in the portfolio!)
    clean_port_es: list[list[float]] = [[] for _ in range(6)]
    radar_toward_es: list[list[float]] = [[] for _ in range(6)]
    radar_avoid_es: list[list[float]] = [[] for _ in range(6)]
    for r in range(n_rounds):
        rc = simulate_synthetic_smoke_round(arena, steps=140, esp_tracking=False, seed=4000 + r)
        sc, _ = audit_round_path_a(
            rc, arena, cfg, observer_team=3, run_ffbs_ecrt_comparator=False, seed=20 + r
        )
        for i_c, val_c in enumerate(
            (
                sc[0].copula_aim_evalue,
                sc[0].copula_readiness_evalue,
                sc[0].copula_rotation_toward_evalue,
                sc[0].copula_rotation_avoid_evalue,
                sc[0].copula_clearing_evalue,
                sc[0].copula_utility_evalue,
            )
        ):
            clean_port_es[i_c].append(val_c)

        for mode_offset, bucket in ((0.0, radar_toward_es), (math.pi, radar_avoid_es)):
            rr = simulate_synthetic_smoke_round(
                arena, steps=140, esp_tracking=False, seed=5000 + int(mode_offset * 100) + r
            )
            rng_r = np.random.default_rng(6000 + int(mode_offset * 100) + r)
            for t in range(1, rr.num_steps):
                # Aim stays completely CLEAN/random; ONLY velocity rotates toward/away from mass!
                c_xy = np.mean(rr.positions[t, 5:, :2], axis=0) - rr.positions[t - 1, 0, :2]
                ang = (
                    math.atan2(float(c_xy[1]), float(c_xy[0]))
                    + mode_offset
                    + float(rng_r.normal(0.0, 0.08))
                )
                rr.velocities[t, 0] = [180.0 * math.cos(ang), 180.0 * math.sin(ang), 0.0]
            sr, _ = audit_round_path_a(
                rr, arena, cfg, observer_team=3, run_ffbs_ecrt_comparator=False, seed=20 + r
            )
            for i_c, val_r in enumerate(
                (
                    sr[0].copula_aim_evalue,
                    sr[0].copula_readiness_evalue,
                    sr[0].copula_rotation_toward_evalue,
                    sr[0].copula_rotation_avoid_evalue,
                    sr[0].copula_clearing_evalue,
                    sr[0].copula_utility_evalue,
                )
            ):
                bucket[i_c].append(val_r)

    w_aim, w_rdy, w_rot, w_clr, w_utl = cfg.channel_weights_tuple
    w6 = np.array([w_aim, w_rdy, 0.65 * w_rot, 0.35 * w_rot, w_clr, w_utl], dtype=np.float64)
    ch6 = ("aim", "readiness", "rotation_toward", "rotation_avoid", "clearing", "utility")
    c_p = contemporaneous_portfolio_eprocess(
        np.asarray(clean_port_es, dtype=np.float64), channel_weights=w6, channel_names=ch6
    )
    rt_p = contemporaneous_portfolio_eprocess(
        np.asarray(radar_toward_es, dtype=np.float64), channel_weights=w6, channel_names=ch6
    )
    ra_p = contemporaneous_portfolio_eprocess(
        np.asarray(radar_avoid_es, dtype=np.float64), channel_weights=w6, channel_names=ch6
    )
    assert float(c_p["portfolio_max_log_wealth"]) < thr
    assert float(rt_p["portfolio_max_log_wealth"]) >= thr, (
        f"Pure 2D radar toward cheater missed: port_lw={rt_p['portfolio_max_log_wealth']:.3f}, "
        f"rot_t_lw={rt_p['per_channel_max_log_wealth']['rotation_toward']:.3f}"
    )
    assert float(ra_p["portfolio_max_log_wealth"]) >= thr, (
        f"Pure 2D radar dodge cheater missed: port_lw={ra_p['portfolio_max_log_wealth']:.3f}, "
        f"rot_a_lw={ra_p['per_channel_max_log_wealth']['rotation_avoid']:.3f}"
    )
    assert float(np.mean(radar_toward_es[2])) > 1.45
    assert float(np.mean(radar_avoid_es[3])) > 1.45

    # 3b. Pure Corner-Skipping Closet Cheater (careless knife when empty > 1650 HU, off-axis clear
    #     ONLY when hidden enemy <= 650 HU in front — zero aim lock!)
    clr_clean_e: list[float] = []
    clr_cheat_e: list[float] = []
    rng_cl = np.random.default_rng(8080)
    for _r in range(18):
        st = 140
        px = np.zeros((st, 3), dtype=np.float32)
        pv = np.tile(np.array([150.0, 0.0, 0.0], dtype=np.float32), (st, 1))  # moving +X
        pa = np.ones(st, dtype=np.bool_)
        pr = np.zeros(st, dtype=np.bool_)
        ex = np.full((st, 5, 3), np.nan, dtype=np.float32)
        ea = np.zeros((st, 5), dtype=np.bool_)
        ea[:, 0] = True
        oc = np.ones((st, 5), dtype=np.bool_)
        # Alternate between ambush (x=450 <= 650) and empty zone (x=2200 > 1650)
        is_ambush = rng_cl.random(st) < 0.5
        for t in range(st):
            ex[t, 0] = [450.0, 0.0, 0.0] if is_ambush[t] else [2200.0, 0.0, 0.0]
        # Clean player clears independently of hidden occupancy
        wc_c = np.where(rng_cl.random(st) < 0.35, 3, 1).astype(np.int8)
        yw_c = np.where(rng_cl.random(st) < 0.5, 45.0, 0.0).astype(np.float32)
        # Closet cheater reacts with realistic 250ms latency to `is_ambush[t - 1]`!
        amb_prev = np.concatenate([[is_ambush[0]], is_ambush[:-1]])
        wc_x = np.where(amb_prev, 1, 3).astype(np.int8)
        yw_x = np.where(amb_prev, 45.0, 0.0).astype(np.float32)
        for wc_arr, yw_arr, bucket in ((wc_c, yw_c, clr_clean_e), (wc_x, yw_x, clr_cheat_e)):
            dec_cl = extract_prospective_decisions(
                px, yw_arr, pa, wc_arr, pr, ex, ea, oc, player_vel_xyz=pv
            )
            n_cl = int(dec_cl.clearing_step_indices.shape[0])
            p_cl = np.full((n_cl, 3), 1.0 / 3.0, dtype=np.float64)
            q_cl = np.array([0.5, 0.0, 0.0, 0.5], dtype=np.float64)
            q_cl_b = np.broadcast_to(q_cl, (n_cl, 4))
            ec, _ = copula_decision_evalue(
                dec_cl.clearing_action_bins, dec_cl.clearing_enemy_bins, g_clr, p_cl, q_cl_b
            )
            bucket.append(fixed_budget_round_evalue(ec, budget=cfg.clearing_decision_budget))
    assert 0.90 <= float(np.mean(clr_clean_e)) <= 1.10
    assert float(np.mean(clr_cheat_e)) > 1.32, f"Corner-skipping cheat weak: {np.mean(clr_cheat_e)}"
    clr_port = contemporaneous_portfolio_eprocess(
        np.asarray([clr_cheat_e], dtype=np.float64), channel_names=("clearing",)
    )
    assert float(clr_port["portfolio_max_log_wealth"]) >= thr

    # 3c. Pure Pre-Nading Utility Wallhacker (throws grenade toward hidden enemy sector!)
    utl_clean_e: list[float] = []
    utl_cheat_e: list[float] = []
    rng_u = np.random.default_rng(9090)
    for _r in range(12):
        st = 80
        px = np.zeros((st, 3), dtype=np.float32)
        pa = np.ones(st, dtype=np.bool_)
        pr = np.zeros(st, dtype=np.bool_)
        wc_u = np.full(st, 4, dtype=np.int8)  # holding grenade
        ut_u = np.zeros(st, dtype=np.bool_)
        ut_u[2::3] = True
        ex = np.full((st, 5, 3), np.nan, dtype=np.float32)
        ea = np.zeros((st, 5), dtype=np.bool_)
        ea[:, 0] = True
        oc = np.ones((st, 5), dtype=np.bool_)
        e_angs = rng_u.uniform(-180.0, 180.0, size=st)
        for t in range(st):
            rad = math.radians(float(e_angs[t]))
            ex[t, 0] = [600.0 * math.cos(rad), 600.0 * math.sin(rad), 0.0]
        yw_uc = rng_u.uniform(-180.0, 180.0, size=st).astype(np.float32)
        # Pre-nading wallhacker aims throw at enemy position from `t - 1` (realistic 250ms latency)
        yw_ux = np.concatenate([[e_angs[0]], e_angs[:-1]]).astype(np.float32)
        for yw_arr, bucket in ((yw_uc, utl_clean_e), (yw_ux, utl_cheat_e)):
            dec_u = extract_prospective_decisions(
                px, yw_arr, pa, wc_u, pr, ex, ea, oc, player_utility_thrown=ut_u
            )
            n_u = int(dec_u.utility_step_indices.shape[0])
            p_u = np.full((n_u, 13), 1.0 / 13.0, dtype=np.float64)
            q_u = np.full((n_u, 12), 1.0 / 12.0, dtype=np.float64)
            eu, _ = copula_decision_evalue(
                dec_u.utility_action_bins, dec_u.utility_enemy_bins, g_utl, p_u, q_u
            )
            bucket.append(fixed_budget_round_evalue(eu, budget=cfg.utility_decision_budget))
    assert 0.90 <= float(np.mean(utl_clean_e)) <= 1.10
    assert float(np.mean(utl_cheat_e)) > 1.45, (
        f"Pre-nading utility cheat weak: {np.mean(utl_cheat_e)}"
    )
    utl_port = contemporaneous_portfolio_eprocess(
        np.asarray([utl_cheat_e], dtype=np.float64), channel_names=("utility",)
    )
    assert float(utl_port["portfolio_max_log_wealth"]) >= thr
