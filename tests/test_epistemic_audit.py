"""Tests for Ville e-processes, Model-X E-CRT, Sparse-Toggle Mixture, e-SR, & Causal Bluffing."""

from __future__ import annotations

import math

import numpy as np
import torch

from e_audit.eval.epistemic_audit import (
    calibrate_null_eprocess,
    causal_bluff_decomposition,
    e_shiryaev_roberts,
    evaluate_audit_scores,
    model_x_ecrt_evalue,
    no_free_advantage_bound,
    sparse_toggle_mixture_eprocess,
)


def test_ville_eprocess_holds_extreme_tail_fpr_and_catches_closet_esp() -> None:
    rng = np.random.default_rng(101)
    cal = rng.normal(-0.02, 0.30, size=(3000, 150))
    params = calibrate_null_eprocess(cal, alpha=1e-3)

    clean_test = rng.normal(-0.02, 0.30, size=(2000, 150))
    res_clean = evaluate_audit_scores(clean_test, params)
    assert float(res_clean["eprocess_flag_rate"]) <= 0.005

    cheat_test = rng.normal(-0.02, 0.30, size=(400, 150))
    cheat_test[rng.random(cheat_test.shape) < 0.25] += 0.70
    res_cheat = evaluate_audit_scores(cheat_test, params)
    assert float(res_cheat["eprocess_flag_rate"]) > 0.85


def test_model_x_ecrt_exact_expectation_one_under_arbitrary_misspecification() -> None:
    torch.manual_seed(0)
    m = 15
    draws = torch.randn(5000, 4, m + 1) * 2.5 + 1.3
    e_vals = model_x_ecrt_evalue(draws[..., 0], draws[..., 1:], is_log_score=True)
    assert abs(float(e_vals.mean().item()) - 1.0) < 0.03


def test_sparse_toggle_mixture_and_esr_catch_clutch_bursts() -> None:
    rng = np.random.default_rng(7)
    clean_e = rng.lognormal(mean=-0.08, sigma=0.4, size=(500, 60))
    clean_e /= clean_e.mean()
    burst_e = clean_e[:100].copy()
    burst_e[:, 40:] *= 3.0

    clean_mix = sparse_toggle_mixture_eprocess(clean_e)
    burst_mix = sparse_toggle_mixture_eprocess(burst_e)
    assert float(np.mean(burst_mix > math.log(1000.0))) > 0.70
    assert float(np.mean(clean_mix > math.log(1000.0))) < 0.02

    sr_clean = e_shiryaev_roberts(clean_e)
    sr_burst = e_shiryaev_roberts(burst_e)
    assert float(np.median(sr_burst)) > float(np.median(sr_clean)) * 50.0


def test_no_free_advantage_bound_monotone_in_rounds() -> None:
    b10 = no_free_advantage_bound(10, alpha=1e-4, h_eff=2.0)
    b1000 = no_free_advantage_bound(1000, alpha=1e-4, h_eff=2.0)
    assert b10 > b1000 * 9.0


def test_causal_bluff_decomposition_separates_true_bluff_from_passive_stealth() -> None:
    # 16 NavMesh cells on a 4x4 grid
    xs, ys = torch.meshgrid(torch.linspace(-6, 6, 4), torch.linspace(-6, 6, 4), indexing="ij")
    centers = torch.stack([xs, ys, torch.zeros_like(xs)], dim=-1)  # (4, 4, 3)
    p_future = torch.tensor([[-5.0, 5.0, 0.0]])
    lp_no_cue = torch.zeros(1, 4, 4)
    dists_right = torch.norm(centers - torch.tensor([5.0, 5.0, 0.0]), dim=-1)
    lp_decoy = (-dists_right * 0.8).unsqueeze(0)

    bluff = causal_bluff_decomposition(lp_decoy, lp_no_cue, p_future, centers)
    passive = causal_bluff_decomposition(lp_no_cue, lp_no_cue, p_future, centers)
    assert float(bluff["steering_kl"].item()) > 0.5
    assert float(bluff["misdirection"].item()) > 1.0
    assert float(bluff["causal_bluff_score"].item()) > float(passive["causal_bluff_score"].item())
