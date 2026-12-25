"""Path A Primary Statistical Engine: Doubly Normalized Copula E-Values & Valid Aggregation.

Implements the adversarially hardened 2026 statistical foundation:
  1. **Doubly Normalized Decision-Level Copula E-Values** (Bortolato & Roma, arXiv:2612.10837)
     with exact zero-support row/column normalization & finite-sample residual deflation.
  2. **Fixed Ex-Ante Budget Within-Round Aggregation** (`fixed_budget_round_evalue`) preserving
     exact `E_0[E_r] == 1` even when round length or eligible decision count is random!
  3. **Strict Pre-Decision (`<= t - 1`) Prospective Decision Extractor:**
     - Channel 0 (`World-Frame Aim Sector`, 12x12 contiguous 30-deg compass sectors): detects
       BOTH sustained locked-on wallhack tracking (0-1 deg noise!) AND snap glances, with ZERO
       selection bias on `yaw[t]`, `pitch[t]`, `pos[t]`, `alive[t]`, or `occ[t]`!
     - Channel 1 (`Readiness Transition Hazard`, 2x6): strictly F_{t-}-eligible pre-vulnerable
       decisions with explicit `VALID_WEAPON` checking.
  4. **Marginal Match Averaging** (`match_marginal_mean_evalue`, valid under arbitrary persistent
     cross-round dependence) + **Contemporaneous Portfolio E-Process** (exploratory sequential
     score calibrated by match-level split-conformal unless conditional independence holds!).
  5. **Positive-Semidefinite Bartlett Temporal GCM** (`1/n` lag normalization, `n >= 4` guard).
  6. **Exact FP64 Model-X E-CRT** with sharp TV deflation `1 + K*delta - delta^K`, **plain e-BH**,
     **Clopper-Pearson bounds**, and **contamination-robust match-level split-conformal p-values**.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TypedDict

import numpy as np
import torch
from numpy.typing import NDArray
from scipy.stats import beta as scipy_beta

from e_audit.data.schema import VALID_POS, VALID_VEL, VALID_VIEW, VALID_WEAPON, WEAPON_CLASS_GRENADE
from e_audit.native.accel import sinkhorn_double_norm_batch, sparse_toggle_trajectory_batch

_MAX_ROUND_E: float = 1e150


def _validate_alpha(alpha: float, *, name: str = "alpha") -> float:
    if not math.isfinite(alpha) or not (0.0 < alpha < 1.0):
        raise ValueError(f"{name} must be finite and in (0, 1), got {alpha}")
    return float(alpha)


def _validate_toggle_grid(toggle_grid: tuple[float, ...]) -> tuple[float, ...]:
    if len(toggle_grid) == 0:
        raise ValueError("toggle_grid must be non-empty")
    for rho in toggle_grid:
        if not math.isfinite(rho) or not (0.0 <= rho <= 1.0):
            raise ValueError(f"toggle_grid entries must be finite in [0, 1], got {rho}")
    return toggle_grid


# ---------------------------------------------------------------------------
# 1. Doubly Normalized Decision-Level Copula E-Values (Primary Detector)
# ---------------------------------------------------------------------------


def sinkhorn_double_normalize(
    g_interaction: NDArray[np.float64],
    p_action: NDArray[np.float64],
    q_enemy: NDArray[np.float64],
    *,
    max_iters: int = 40,
    tol: float = 1e-7,
    use_native: bool = True,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Compute weighted Sinkhorn double normalization `H(a, x) = u_a G(a, x) v_x`.

    Enforces `sum_x q_x H(a, x) = 1` for EVERY row `a` AND `sum_a p_a H(a, x) = 1` for EVERY
    column `x` (including zero-estimated-support rows/columns!).
    """
    g_arr = np.asarray(g_interaction, dtype=np.float64)
    p_arr = np.asarray(p_action, dtype=np.float64)
    q_arr = np.asarray(q_enemy, dtype=np.float64)
    squeeze = g_arr.ndim == 2
    if squeeze:
        g_arr = g_arr[None, :, :]
        p_arr = p_arr[None, :]
        q_arr = q_arr[None, :]
    h_batch, err_batch = sinkhorn_double_norm_batch(
        g_arr, p_arr, q_arr, max_iters=max_iters, tol=tol, use_native=use_native
    )
    if squeeze:
        return h_batch[0], err_batch
    return h_batch, err_batch


def copula_decision_evalue(
    action_idx: NDArray[np.int64],
    enemy_state_idx: NDArray[np.int64],
    g_interaction: NDArray[np.float64],
    p_action: NDArray[np.float64],
    q_enemy: NDArray[np.float64],
    *,
    bet_lambda: float | NDArray[np.float64] = 0.5,
    max_iters: int = 40,
    tol: float = 1e-7,
    deflate_numerical_error: bool = True,
    use_native: bool = True,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Compute doubly normalized Copula e-values for B decisions (accepts 2D or 3D G!)."""
    a_idx = np.asarray(action_idx, dtype=np.int64).reshape(-1)
    x_idx = np.asarray(enemy_state_idx, dtype=np.int64).reshape(-1)
    b = int(a_idx.shape[0])
    if x_idx.shape[0] != b:
        raise ValueError(f"action_idx length {b} != enemy_state_idx length {x_idx.shape[0]}")
    if b == 0:
        return np.ones(0, dtype=np.float64), np.zeros(0, dtype=np.float64)

    g_arr = np.asarray(g_interaction, dtype=np.float64)
    p_arr = np.asarray(p_action, dtype=np.float64)
    q_arr = np.asarray(q_enemy, dtype=np.float64)
    if g_arr.ndim == 2:
        g_arr = np.broadcast_to(g_arr, (b, g_arr.shape[0], g_arr.shape[1]))
    if p_arr.ndim == 1:
        p_arr = np.broadcast_to(p_arr, (b, p_arr.shape[0]))
    if q_arr.ndim == 1:
        q_arr = np.broadcast_to(q_arr, (b, q_arr.shape[0]))

    h_batch, max_err = sinkhorn_double_norm_batch(
        g_arr, p_arr, q_arr, max_iters=max_iters, tol=tol, use_native=use_native
    )
    j_dim, l_dim = int(h_batch.shape[1]), int(h_batch.shape[2])
    lam = np.broadcast_to(np.asarray(bet_lambda, dtype=np.float64), (b,))
    if not np.all(np.isfinite(lam)) or np.any((lam < 0.0) | (lam > 1.0)):
        raise ValueError("bet_lambda must be finite and in [0, 1]")

    e_out = np.ones(b, dtype=np.float64)
    for i in range(b):
        ai = int(a_idx[i])
        xi = int(x_idx[i])
        if not (0 <= ai < j_dim and 0 <= xi < l_dim):
            e_out[i] = 1.0
            continue
        h_val = float(h_batch[i, ai, xi])
        if deflate_numerical_error:
            h_val = h_val / (1.0 + max(0.0, float(max_err[i])))
        e_out[i] = max(0.0, (1.0 - float(lam[i])) + float(lam[i]) * h_val)
    return e_out, max_err


def fixed_budget_round_evalue(
    decision_evalues: NDArray[np.float64],
    *,
    budget: int,
) -> float:
    """Strictly valid fixed-ex-ante-budget round e-value (fixes GPT P0.2 & Opus P1.5!).

    Places up to `budget` eligible F_{t-}-measurable decisions into fixed ex-ante slots weighted
    by `1 / budget`, padding unused slots with neutral `1.0`:
        E_r = 1 + (1 / budget) * sum_{k=0}^{min(D, budget)-1} (E_k - 1).
    By linearity + tower property, `E_0[E_r] == 1` EXACTLY even when `D` is random or stops early!
    """
    b = max(1, int(budget))
    arr = np.asarray(decision_evalues, dtype=np.float64).reshape(-1)
    if arr.size == 0:
        return 1.0
    used = np.where(np.isfinite(arr[:b]), np.maximum(arr[:b], 0.0), 1.0)
    return float(1.0 + np.sum(used - 1.0) / float(b))


def match_marginal_mean_evalue(
    round_evalues: NDArray[np.float64],
    *,
    match_round_budget: int = 24,
) -> float:
    """Strictly valid marginal match e-value under ARBITRARY cross-round persistence (GPT P0.4!).

    Uses fixed ex-ante match round budget `R_budget` so `E_0[E_match] <= 1` holds unconditionally
    even when hidden enemy habits persist across rounds!
    """
    return fixed_budget_round_evalue(round_evalues, budget=match_round_budget)


# ---------------------------------------------------------------------------
# 2. Temporal Generalized Covariance Measure (PSD Bartlett HAC)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TemporalGCMResult:
    """Orthogonalized residual-product GCM statistic with PSD Bartlett HAC variance."""

    mean_residual_product: float
    z_statistic: float
    std_error: float
    num_decisions: int


def temporal_gcm_statistic(
    y_action: NDArray[np.float64],
    m_hat_action: NDArray[np.float64],
    x_enemy: NDArray[np.float64],
    q_hat_enemy: NDArray[np.float64],
    *,
    max_lag: int = 4,
    min_samples: int = 4,
) -> TemporalGCMResult:
    """Compute PSD Bartlett HAC Temporal GCM (fixes non-PSD `1/(n-l)` & short-seq blowup!)."""
    y = np.asarray(y_action, dtype=np.float64)
    m = np.asarray(m_hat_action, dtype=np.float64)
    x = np.asarray(x_enemy, dtype=np.float64)
    q = np.asarray(q_hat_enemy, dtype=np.float64)
    if not (y.shape == m.shape == x.shape == q.shape):
        raise ValueError(f"Shape mismatch: {y.shape}, {m.shape}, {x.shape}, {q.shape}")
    psi = (y - m) * (x - q) if y.ndim == 1 else np.sum((y - m) * (x - q), axis=-1)
    psi = psi[np.isfinite(psi)]
    n = int(psi.shape[0])
    if n < max(2, int(min_samples)):
        return TemporalGCMResult(float(np.mean(psi)) if n > 0 else 0.0, 0.0, 0.0, n)

    mean_psi = float(np.mean(psi))
    centered = psi - mean_psi
    # Consistent `1 / n` divisor guarantees Bartlett kernel PSD long-run variance >= 0!
    gamma0 = float(np.dot(centered, centered)) / float(n)
    if gamma0 <= 1e-12:
        return TemporalGCMResult(mean_psi, 0.0, 0.0, n)

    l_eff = min(max(0, int(max_lag)), n - 1)
    long_run_var = gamma0
    for lag in range(1, l_eff + 1):
        w = 1.0 - float(lag) / float(l_eff + 1)
        cov = float(np.dot(centered[lag:], centered[:-lag])) / float(n)
        long_run_var += 2.0 * w * cov
    if long_run_var <= 1e-12:
        return TemporalGCMResult(mean_psi, 0.0, 0.0, n)
    se = math.sqrt(long_run_var / float(n))
    z_stat = mean_psi / se
    return TemporalGCMResult(
        mean_residual_product=mean_psi,
        z_statistic=z_stat,
        std_error=se,
        num_decisions=n,
    )


# ---------------------------------------------------------------------------
# 3. Exact FP64 Model-X E-CRT with Sharp Distribution-Free TV Deflation
# ---------------------------------------------------------------------------


def sharp_tv_deflation_factor(num_counterfactuals: int, tv_delta: float) -> float:
    """Exact worst-case distribution-free TV bound: `1 + K * delta - delta^K` (`K = M + 1`)."""
    if not math.isfinite(tv_delta) or tv_delta < 0.0:
        raise ValueError(f"tv_delta must be finite and >= 0, got {tv_delta}")
    d = min(float(tv_delta), 1.0)
    k = max(1, int(num_counterfactuals) + 1)
    if d == 0.0:
        return 1.0
    return 1.0 + float(k) * d - (d**k)


def model_x_ecrt_evalue(
    true_score: torch.Tensor,
    counterfactual_scores: torch.Tensor,
    *,
    is_log_score: bool = True,
    null_deflation_delta: float = 0.0,
) -> torch.Tensor:
    """Exact Finite-Sample FP64 Model-X E-CRT e-value with max-shift subtraction & sharp TV."""
    if not math.isfinite(null_deflation_delta) or null_deflation_delta < 0.0:
        raise ValueError(
            f"null_deflation_delta must be finite and >= 0, got {null_deflation_delta}"
        )
    if (
        counterfactual_scores.ndim != true_score.ndim + 1
        or counterfactual_scores.shape[:-1] != true_score.shape
    ):
        raise ValueError(
            f"Shape mismatch: true_score {tuple(true_score.shape)} vs "
            f"counterfactual_scores {tuple(counterfactual_scores.shape)}"
        )

    t_f64 = true_score.to(dtype=torch.float64)
    cf_f64 = counterfactual_scores.to(dtype=torch.float64)
    if t_f64.numel() == 0:
        return torch.empty_like(t_f64)

    m = int(cf_f64.shape[-1])
    if m == 0:
        return torch.ones_like(t_f64)

    k = m + 1
    all_scores = torch.cat([t_f64.unsqueeze(-1), cf_f64], dim=-1)
    if is_log_score:
        all_clean = torch.nan_to_num(all_scores, nan=0.0, posinf=1e4, neginf=-1e4)
        row_max = all_clean.max(dim=-1, keepdim=True).values
        shifted = all_clean - row_max
        weights = torch.exp(torch.clamp(shifted, min=-745.0, max=0.0))
        denom = weights.sum(dim=-1)
        e_val = torch.where(denom > 0.0, float(k) * weights[..., 0] / denom, torch.ones_like(t_f64))
    else:
        g_all = torch.clamp(
            torch.nan_to_num(all_scores, nan=0.0, posinf=1e12, neginf=0.0), min=0.0, max=1e12
        )
        denom = g_all.sum(dim=-1)
        e_val = torch.where(denom > 0.0, float(k) * g_all[..., 0] / denom, torch.ones_like(t_f64))

    if null_deflation_delta > 0.0:
        e_val = e_val / sharp_tv_deflation_factor(m, null_deflation_delta)
    return e_val


def bidirectional_ecrt_evalue(
    true_score: torch.Tensor,
    counterfactual_scores: torch.Tensor,
    *,
    is_log_score: bool = True,
    null_deflation_delta: float = 0.0,
) -> torch.Tensor:
    """Two-sided E-CRT mixture `0.5 * E(g) + 0.5 * E(1/g)`."""
    e_pos = model_x_ecrt_evalue(
        true_score,
        counterfactual_scores,
        is_log_score=is_log_score,
        null_deflation_delta=null_deflation_delta,
    )
    if is_log_score:
        e_neg = model_x_ecrt_evalue(
            -true_score,
            -counterfactual_scores,
            is_log_score=True,
            null_deflation_delta=null_deflation_delta,
        )
    else:
        g_t = torch.clamp(
            torch.nan_to_num(true_score.to(dtype=torch.float64), nan=1.0, posinf=1e12, neginf=0.0),
            min=1e-12,
            max=1e12,
        )
        g_cf = torch.clamp(
            torch.nan_to_num(
                counterfactual_scores.to(dtype=torch.float64), nan=1.0, posinf=1e12, neginf=0.0
            ),
            min=1e-12,
            max=1e12,
        )
        e_neg = model_x_ecrt_evalue(
            1.0 / g_t,
            1.0 / g_cf,
            is_log_score=False,
            null_deflation_delta=null_deflation_delta,
        )
    return 0.5 * (e_pos + e_neg)


# ---------------------------------------------------------------------------
# 4. Sequential Portfolio Aggregation & Plain e-BH
# ---------------------------------------------------------------------------


def sparse_toggle_wealth_trajectories(
    round_evalues: NDArray[np.float64],
    *,
    toggle_grid: tuple[float, ...] = (0.05, 0.1, 0.25, 0.5, 1.0),
    use_native: bool = True,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Return `(log_wealth_traj (B, R), running_max_log_wealth (B,), terminal_wealth (B,))`.

    Note on contract (GPT-6.3 P0.4): across-round multiplication requires round-to-round
    conditional validity `E_0[E_r | G_{r-1}] <= 1` (e.g., exact `p_hat = p` or conditionally
    independent rounds). On real matches with persistent habits, calibrate via split-conformal
    or use `match_marginal_mean_evalue` for unconditional marginal validity!
    """
    _validate_toggle_grid(toggle_grid)
    arr = np.asarray(round_evalues, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D array (B, R), got {arr.shape}")
    b, r = arr.shape
    if b == 0 or r == 0:
        return (
            np.zeros((b, r), dtype=np.float64),
            np.zeros(b, dtype=np.float64),
            np.ones(b, dtype=np.float64),
        )
    clean = np.where(np.isnan(arr), 1.0, np.clip(arr, 0.0, _MAX_ROUND_E))
    traj, max_lw, _ = sparse_toggle_trajectory_batch(
        clean, toggle_grid=toggle_grid, use_native=use_native
    )
    term_lw = traj[:, -1]
    term_e = np.where(
        np.isfinite(term_lw),
        np.exp(np.clip(term_lw, -745.0, 690.0)),
        np.where(term_lw > 0.0, 1e300, 0.0),
    )
    return traj, np.maximum(0.0, max_lw), np.asarray(term_e, dtype=np.float64)


def sparse_toggle_mixture_eprocess(
    round_evalues: NDArray[np.float64],
    *,
    toggle_grid: tuple[float, ...] = (0.05, 0.1, 0.25, 0.5, 1.0),
) -> NDArray[np.float64]:
    _, max_lw, _ = sparse_toggle_wealth_trajectories(round_evalues, toggle_grid=toggle_grid)
    return max_lw


class PortfolioEProcessResult(TypedDict):
    """Typed output of `contemporaneous_portfolio_eprocess`."""

    portfolio_max_log_wealth: float
    portfolio_terminal_evalue: float
    portfolio_log_wealth_traj: NDArray[np.float64]
    per_channel_max_log_wealth: dict[str, float]


def contemporaneous_portfolio_eprocess(
    channel_evalues: NDArray[np.float64],
    *,
    channel_weights: NDArray[np.float64] | None = None,
    channel_names: tuple[str, ...] | None = None,
    toggle_grid: tuple[float, ...] = (0.05, 0.1, 0.25, 0.5, 1.0),
) -> PortfolioEProcessResult:
    """Contemporaneous Multi-Channel Portfolio E-Process (averages `M_{c, r}` BEFORE max!)."""
    _validate_toggle_grid(toggle_grid)
    arr = np.asarray(channel_evalues, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D array (C, R), got {arr.shape}")
    c_cnt, r_cnt = arr.shape
    if channel_names is not None and len(channel_names) != c_cnt:
        raise ValueError(f"channel_names len {len(channel_names)} != num channels {c_cnt}")
    names = channel_names if channel_names is not None else tuple(f"ch_{i}" for i in range(c_cnt))

    if c_cnt == 0 or r_cnt == 0:
        return {
            "portfolio_max_log_wealth": 0.0,
            "portfolio_terminal_evalue": 1.0,
            "portfolio_log_wealth_traj": np.zeros(r_cnt, dtype=np.float64),
            "per_channel_max_log_wealth": {names[i]: 0.0 for i in range(c_cnt)},
        }

    if channel_weights is None:
        w = np.full(c_cnt, 1.0 / float(c_cnt), dtype=np.float64)
    else:
        w = np.asarray(channel_weights, dtype=np.float64).reshape(-1)
        if (
            w.shape[0] != c_cnt
            or np.any(~np.isfinite(w))
            or np.any(w < 0.0)
            or float(w.sum()) <= 0.0
        ):
            raise ValueError("channel_weights must be finite, non-negative, and sum > 0")
        w = w / float(w.sum())

    ch_log_traj, ch_max_lw, _ = sparse_toggle_wealth_trajectories(arr, toggle_grid=toggle_grid)
    log_w = np.where(w > 0.0, np.log(np.maximum(w, 1e-300)), -np.inf)
    shifted_terms = ch_log_traj + log_w[:, None]
    port_traj = np.full(r_cnt, -np.inf, dtype=np.float64)
    for r in range(r_cnt):
        col = shifted_terms[:, r]
        fin = col[np.isfinite(col)]
        if fin.size > 0:
            m = float(np.max(fin))
            s = float(np.sum(np.exp(np.clip(fin - m, -745.0, 0.0))))
            if s > 0.0:
                port_traj[r] = m + math.log(s)

    fin_traj = port_traj[np.isfinite(port_traj)]
    port_max_lw = max(0.0, float(np.max(fin_traj))) if fin_traj.size > 0 else 0.0
    term_lw = float(port_traj[-1])
    port_term_e = (
        math.exp(min(max(term_lw, -745.0), 690.0))
        if math.isfinite(term_lw)
        else (1e300 if term_lw > 0.0 else 0.0)
    )
    return {
        "portfolio_max_log_wealth": port_max_lw,
        "portfolio_terminal_evalue": port_term_e,
        "portfolio_log_wealth_traj": port_traj,
        "per_channel_max_log_wealth": {names[i]: float(ch_max_lw[i]) for i in range(c_cnt)},
    }


def plain_ebh_ban_wave(
    account_evalues: NDArray[np.float64],
    *,
    fdr_alpha: float = 0.05,
) -> tuple[NDArray[np.bool_], int]:
    """Strictly valid plain e-BH (Wang & Ramdas 2022) on valid terminal/marginal e-values ONLY."""
    _validate_alpha(fdr_alpha, name="fdr_alpha")
    raw = np.asarray(account_evalues, dtype=np.float64)
    if raw.ndim != 1:
        raise ValueError(f"Expected 1D array of account e-values, got shape {raw.shape}")
    n = int(raw.shape[0])
    if n == 0:
        return np.zeros(0, dtype=np.bool_), 0

    e = np.where(np.isnan(raw), 0.0, np.maximum(raw, 0.0))
    order = np.argsort(-e, kind="mergesort")
    e_sorted = e[order]
    ranks = np.arange(1, n + 1, dtype=np.float64)
    thresholds = float(n) / (fdr_alpha * ranks)
    passing = np.where(e_sorted >= thresholds)[0]
    k_star = int(passing[-1] + 1) if passing.size > 0 else 0

    flagged = np.zeros(n, dtype=np.bool_)
    if k_star > 0:
        flagged[order[:k_star]] = True
    return flagged, k_star


# ---------------------------------------------------------------------------
# 5. Honest Independent Match-Level Split-Conformal & Clopper-Pearson Bounds
# ---------------------------------------------------------------------------


def clopper_pearson_upper(num_flags: int, num_trials: int, *, confidence: float = 0.95) -> float:
    """Exact one-sided Clopper-Pearson upper confidence bound on FPR."""
    if num_trials <= 0:
        return 1.0
    k = max(0, min(int(num_flags), int(num_trials)))
    if k >= num_trials:
        return 1.0
    alpha = 1.0 - float(confidence)
    if k == 0:
        return float(1.0 - (alpha ** (1.0 / float(num_trials))))
    return float(scipy_beta.ppf(1.0 - alpha, k + 1, num_trials - k))


def split_conformal_pvalues(
    cal_scores: NDArray[np.float64],
    test_scores: NDArray[np.float64],
    *,
    contamination_upper_bound: float = 0.0,
) -> NDArray[np.float64]:
    """Independent match-level split-conformal p-values with contamination correction."""
    if not (0.0 <= contamination_upper_bound < 1.0):
        raise ValueError(
            f"contamination_upper_bound must be in [0, 1), got {contamination_upper_bound}"
        )
    cal = np.asarray(cal_scores, dtype=np.float64).reshape(-1)
    cal = cal[np.isfinite(cal)]
    test = np.asarray(test_scores, dtype=np.float64).reshape(-1)
    n_cal = int(cal.shape[0])
    if n_cal == 0:
        return np.ones_like(test, dtype=np.float64)

    cal_sorted = np.sort(cal)
    idx = np.searchsorted(cal_sorted, test, side="left")
    ge_count = n_cal - idx
    p_conf = (1.0 + ge_count.astype(np.float64)) / float(n_cal + 1)
    p_conf = np.where(np.isfinite(test), p_conf, 1.0)
    if contamination_upper_bound > 0.0:
        p_conf = np.minimum(1.0, p_conf / (1.0 - float(contamination_upper_bound)))
    return np.asarray(p_conf, dtype=np.float64)


# ---------------------------------------------------------------------------
# 6. Strict Pre-Decision (<= t-1) Prospective Decision Extractor
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ProspectiveDecisionBatch:
    """Strictly F_{t-}-eligible 5-channel prospective decisions (ZERO current-action bias!).

    - Channel 0 (`aim_*`, J x J contiguous 30-deg world-compass sectors):
        Eligibility at step `t >= 1` depends STRICTLY on cutoff `t - 1`:
        `player_alive[t - 1] & valid_pos[t - 1] & exists_occluded_enemy[t - 1]`.
        Detects BOTH sustained locked-on wallhack tracking (0-1 deg noise!) AND snap glances.
    - Channel 1 (`readiness_*`, 2 x L_dist):
        Eligibility depends STRICTLY on cutoff `t - 1`:
        `player_alive[t - 1] & valid_weapon[t - 1] & prev_vulnerable[t - 1] & exists_occ[t - 1]`.
    - Channel 2 (`rotation_*`, (1 + R) x R macro movement vs hidden enemy mass centroid):
        Eligibility depends STRICTLY on cutoff `t - 1`:
        `player_alive[t - 1] & valid_pos[t - 1] & valid_vel[t - 1] & exists_occ[t - 1]`.
        Catches 2D radar / macro closet cheaters who rotate early toward hidden executes (CT)
        or systematically dodge hidden CT stacks (T) without putting crosshair through walls!
    - Channel 3 (`clearing_*`, 3 x 4 corner-clearing posture vs hidden zone occupancy):
        Eligibility depends STRICTLY on moving at cutoff `t - 1` (`speed_xy[t - 1] >= 50 HU/s`).
        Catches closet cheaters who run carelessly with knife/utility when a zone is empty and
        switch to off-axis corner-clearing ONLY when a hidden enemy lurks nearby!
    - Channel 4 (`utility_*`, (1 + J) x J grenade throw direction vs hidden enemy sector):
        Eligibility depends STRICTLY on holding a grenade at cutoff `t - 1`
        (`weapon_class[t - 1] == WEAPON_CLASS_GRENADE`). Catches wallhack pre-nades/flashes!
    """

    aim_step_indices: NDArray[np.int32]
    aim_action_bins: NDArray[np.int64]
    aim_enemy_bins: NDArray[np.int64]
    num_aim_action_bins: int
    num_aim_enemy_bins: int

    readiness_step_indices: NDArray[np.int32]
    readiness_action_bins: NDArray[np.int64]
    readiness_enemy_bins: NDArray[np.int64]
    num_readiness_dist_bins: int

    rotation_step_indices: NDArray[np.int32]
    rotation_action_bins: NDArray[np.int64]
    rotation_enemy_bins: NDArray[np.int64]
    num_rotation_bins: int

    clearing_step_indices: NDArray[np.int32]
    clearing_action_bins: NDArray[np.int64]
    clearing_enemy_bins: NDArray[np.int64]
    num_clearing_threat_bins: int

    utility_step_indices: NDArray[np.int32]
    utility_action_bins: NDArray[np.int64]
    utility_enemy_bins: NDArray[np.int64]
    num_utility_sector_bins: int


def angle_to_compass_sector(angle_deg: float, num_sectors: int) -> int:
    """Map world-frame angle in degrees cleanly into contiguous sector `0..num_sectors-1`."""
    width = 360.0 / float(num_sectors)
    # Shift by +width/2 so sector 0 is centered cleanly at 0 deg ([-15, +15) for 12 sectors)
    norm = (angle_deg + 0.5 * width) % 360.0
    return int(norm // width) % num_sectors


def _shortest_angle_diff_deg(a_deg: float, b_deg: float) -> float:
    return abs(((a_deg - b_deg + 180.0) % 360.0) - 180.0)


def extract_prospective_decisions(
    player_xyz: NDArray[np.float32],
    player_yaw_deg: NDArray[np.float32],
    player_alive: NDArray[np.bool_],
    player_weapon_class: NDArray[np.int8],
    player_reloading: NDArray[np.bool_],
    enemy_xyz: NDArray[np.float32],
    enemy_alive: NDArray[np.bool_],
    occluded_mask: NDArray[np.bool_],
    *,
    player_valid_bits: NDArray[np.uint32] | None = None,
    player_vel_xyz: NDArray[np.float32] | None = None,
    player_utility_thrown: NDArray[np.bool_] | None = None,
    num_action_bins: int = 12,
    num_dist_bins: int = 6,
    num_rotation_bins: int = 8,
    num_clearing_threat_bins: int = 4,
) -> ProspectiveDecisionBatch:
    """Extract strictly F_{t-}-eligible 5-channel decisions with ZERO current-action bias!"""
    steps = int(player_xyz.shape[0])
    j_bins = max(4, int(num_action_bins))
    d_bins = max(2, int(num_dist_bins))
    r_bins = max(4, int(num_rotation_bins))
    c_bins = max(4, int(num_clearing_threat_bins))
    if steps < 2:
        return ProspectiveDecisionBatch(
            aim_step_indices=np.empty(0, dtype=np.int32),
            aim_action_bins=np.empty(0, dtype=np.int64),
            aim_enemy_bins=np.empty(0, dtype=np.int64),
            num_aim_action_bins=j_bins,
            num_aim_enemy_bins=j_bins,
            readiness_step_indices=np.empty(0, dtype=np.int32),
            readiness_action_bins=np.empty(0, dtype=np.int64),
            readiness_enemy_bins=np.empty(0, dtype=np.int64),
            num_readiness_dist_bins=d_bins,
            rotation_step_indices=np.empty(0, dtype=np.int32),
            rotation_action_bins=np.empty(0, dtype=np.int64),
            rotation_enemy_bins=np.empty(0, dtype=np.int64),
            num_rotation_bins=r_bins,
            clearing_step_indices=np.empty(0, dtype=np.int32),
            clearing_action_bins=np.empty(0, dtype=np.int64),
            clearing_enemy_bins=np.empty(0, dtype=np.int64),
            num_clearing_threat_bins=c_bins,
            utility_step_indices=np.empty(0, dtype=np.int32),
            utility_action_bins=np.empty(0, dtype=np.int64),
            utility_enemy_bins=np.empty(0, dtype=np.int64),
            num_utility_sector_bins=j_bins,
        )

    p_xyz = np.asarray(player_xyz, dtype=np.float64)
    p_yaw = np.asarray(player_yaw_deg, dtype=np.float64)
    p_vel = (
        np.asarray(player_vel_xyz, dtype=np.float64)
        if player_vel_xyz is not None
        else None
    )
    p_util = (
        np.asarray(player_utility_thrown, dtype=np.bool_)
        if player_utility_thrown is not None
        else None
    )
    e_xyz = np.asarray(enemy_xyz, dtype=np.float64)
    if e_xyz.ndim == 2:
        e_xyz = e_xyz[:, None, :]
        e_al = np.asarray(enemy_alive, dtype=np.bool_)[:, None]
        occ = np.asarray(occluded_mask, dtype=np.bool_)[:, None]
    else:
        e_al = np.asarray(enemy_alive, dtype=np.bool_)
        occ = np.asarray(occluded_mask, dtype=np.bool_)
    vbits = (
        np.asarray(player_valid_bits, dtype=np.uint32)
        if player_valid_bits is not None
        else np.full(steps, VALID_POS | VALID_VEL | VALID_VIEW | VALID_WEAPON, dtype=np.uint32)
    )

    aim_steps: list[int] = []
    aim_acts: list[int] = []
    aim_ens: list[int] = []
    rdy_steps: list[int] = []
    rdy_acts: list[int] = []
    rdy_ens: list[int] = []
    rot_steps: list[int] = []
    rot_acts: list[int] = []
    rot_ens: list[int] = []
    clr_steps: list[int] = []
    clr_acts: list[int] = []
    clr_ens: list[int] = []
    utl_steps: list[int] = []
    utl_acts: list[int] = []
    utl_ens: list[int] = []

    for t in range(1, steps):
        prev = t - 1
        # STRICT PRE-DECISION CUTOFF `prev = t - 1` (ZERO dependency on state at t!)
        if not bool(player_alive[prev]):
            continue
        if (int(vbits[prev]) & VALID_POS) == 0 or not np.all(np.isfinite(p_xyz[prev])):
            continue
        # Candidate enemy set determined STRICTLY at cutoff `t - 1`!
        cand_e = e_al[prev] & occ[prev] & np.all(np.isfinite(e_xyz[prev]), axis=-1)
        if not np.any(cand_e):
            continue

        # Nearest enemy selected STRICTLY by pre-decision `t - 1` distance (zero movement leak!)
        cand_indices = np.flatnonzero(cand_e)
        rel_prev = e_xyz[prev, cand_indices, :2] - p_xyz[prev, None, :2]
        dists_prev = np.hypot(rel_prev[:, 0], rel_prev[:, 1])
        best_local = int(np.argmin(dists_prev))
        j_star = int(cand_indices[best_local])
        dist_prev = float(dists_prev[best_local])

        # Target enemy world-compass bearing from fixed pre-decision observer pose `p_xyz[t - 1]`
        # Uses enemy position at `t` if alive & finite, else `t - 1` (independent of A_t!)
        use_cur_e = bool(e_al[t, j_star]) and bool(np.all(np.isfinite(e_xyz[t, j_star, :2])))
        e_xy = e_xyz[t, j_star, :2] if use_cur_e else e_xyz[prev, j_star, :2]
        dx_e = float(e_xy[0] - p_xyz[prev, 0])
        dy_e = float(e_xy[1] - p_xyz[prev, 1])
        enemy_sec = (
            angle_to_compass_sector(math.degrees(math.atan2(dy_e, dx_e)), j_bins)
            if math.hypot(dx_e, dy_e) > 1e-6
            else 0
        )

        # Channel 0: World-frame aim sector of `yaw[t]` (NEVER drops step if dead/invalid at `t`!)
        yaw_valid_t = (
            bool(player_alive[t])
            and ((int(vbits[t]) & VALID_VIEW) != 0)
            and bool(np.isfinite(p_yaw[t]))
        )
        act_sec = angle_to_compass_sector(float(p_yaw[t]), j_bins) if yaw_valid_t else 0
        aim_steps.append(t)
        aim_acts.append(act_sec)
        aim_ens.append(enemy_sec)

        # Channel 1: Readiness hazard — strictly F_{t-}-eligible with VALID_WEAPON check!
        prev_w_ok = (int(vbits[prev]) & VALID_WEAPON) != 0 and int(player_weapon_class[prev]) >= 0
        prev_vuln = prev_w_ok and (
            (int(player_weapon_class[prev]) >= 3) or bool(player_reloading[prev])
        )
        if prev_vuln:
            cur_w_ok = (int(vbits[t]) & VALID_WEAPON) != 0 and int(player_weapon_class[t]) >= 0
            cur_ready = (
                bool(player_alive[t])
                and cur_w_ok
                and (0 <= int(player_weapon_class[t]) <= 2)
                and (not bool(player_reloading[t]))
            )
            dist_bin = min(d_bins - 1, max(0, int(dist_prev / (2400.0 / float(d_bins)))))
            rdy_steps.append(t)
            rdy_acts.append(1 if cur_ready else 0)
            rdy_ens.append(dist_bin)

        # Evaluate ALL occluded enemies in `cand_e(t - 1)` at `t` (fallback `t - 1` if dead)
        if p_vel is not None:
            prev_vel_ok = (int(vbits[prev]) & VALID_VEL) != 0 and bool(
                np.all(np.isfinite(p_vel[prev, :2]))
            )
            if prev_vel_ok:
                # Channel 2: Macro movement/rotation vs hidden enemy mass centroid
                cand_pts = np.empty((cand_indices.shape[0], 3), dtype=np.float64)
                for ci, j_idx in enumerate(cand_indices.tolist()):
                    if bool(e_al[t, j_idx]) and bool(np.all(np.isfinite(e_xyz[t, j_idx]))):
                        cand_pts[ci] = e_xyz[t, j_idx]
                    else:
                        cand_pts[ci] = e_xyz[prev, j_idx]
                centroid_xy = np.mean(cand_pts[:, :2], axis=0)
                cdx = float(centroid_xy[0] - p_xyz[prev, 0])
                cdy = float(centroid_xy[1] - p_xyz[prev, 1])
                macro_sec = (
                    angle_to_compass_sector(math.degrees(math.atan2(cdy, cdx)), r_bins)
                    if math.hypot(cdx, cdy) > 1e-6
                    else 0
                )

                cur_vel_ok = (
                    bool(player_alive[t])
                    and ((int(vbits[t]) & VALID_VEL) != 0)
                    and bool(np.all(np.isfinite(p_vel[t, :2])))
                )
                if cur_vel_ok:
                    vx_t, vy_t = float(p_vel[t, 0]), float(p_vel[t, 1])
                    if math.hypot(vx_t, vy_t) >= 35.0:
                        act_rot = 1 + angle_to_compass_sector(
                            math.degrees(math.atan2(vy_t, vx_t)), r_bins
                        )
                    else:
                        act_rot = 0
                else:
                    act_rot = 0
                rot_steps.append(t)
                rot_acts.append(act_rot)
                rot_ens.append(macro_sec)

                # Channel 3: Corner-clearing / careless posture while moving into a zone!
                vx_p, vy_p = float(p_vel[prev, 0]), float(p_vel[prev, 1])
                speed_prev = math.hypot(vx_p, vy_p)
                if prev_w_ok and speed_prev >= 50.0:
                    vel_heading_prev = math.degrees(math.atan2(vy_p, vx_p))
                    cur_w_ok = (
                        (int(vbits[t]) & VALID_WEAPON) != 0 and int(player_weapon_class[t]) >= 0
                    )
                    cur_ready = (
                        bool(player_alive[t])
                        and cur_w_ok
                        and (0 <= int(player_weapon_class[t]) <= 2)
                        and (not bool(player_reloading[t]))
                    )
                    if not cur_ready:
                        act_clr = 0  # Careless / unarmed / reloading while moving
                    elif yaw_valid_t:
                        off_axis = _shortest_angle_diff_deg(float(p_yaw[t]), vel_heading_prev)
                        act_clr = 2 if off_axis >= 25.0 else 1
                    else:
                        act_clr = 1

                    # Hidden proximity/ambush threat relative to `(p_xyz[t-1], vel_heading[t-1])`
                    d_vec = cand_pts - p_xyz[prev, None, :]
                    d_3d = np.linalg.norm(d_vec, axis=-1)
                    has_ambush = False
                    for ci in range(cand_pts.shape[0]):
                        if float(d_3d[ci]) <= 650.0:
                            b_deg = math.degrees(
                                math.atan2(float(d_vec[ci, 1]), float(d_vec[ci, 0]))
                            )
                            if _shortest_angle_diff_deg(b_deg, vel_heading_prev) <= 90.0:
                                has_ambush = True
                                break
                    min_d3d = float(np.min(d_3d))
                    if has_ambush:
                        clr_thr = 0
                    elif min_d3d <= 950.0:
                        clr_thr = 1
                    elif min_d3d <= 1650.0:
                        clr_thr = 2
                    else:
                        clr_thr = 3
                    clr_steps.append(t)
                    clr_acts.append(act_clr)
                    clr_ens.append(clr_thr)

        # Channel 4: Utility commitment (grenade throw direction vs hidden enemy sector)
        if prev_w_ok and int(player_weapon_class[prev]) == WEAPON_CLASS_GRENADE:
            threw_t = bool(p_util[t]) if p_util is not None else False
            if bool(player_alive[t]) and threw_t and yaw_valid_t:
                act_utl = 1 + angle_to_compass_sector(float(p_yaw[t]), j_bins)
            else:
                act_utl = 0
            utl_steps.append(t)
            utl_acts.append(act_utl)
            utl_ens.append(enemy_sec)

    return ProspectiveDecisionBatch(
        aim_step_indices=np.asarray(aim_steps, dtype=np.int32),
        aim_action_bins=np.asarray(aim_acts, dtype=np.int64),
        aim_enemy_bins=np.asarray(aim_ens, dtype=np.int64),
        num_aim_action_bins=j_bins,
        num_aim_enemy_bins=j_bins,
        readiness_step_indices=np.asarray(rdy_steps, dtype=np.int32),
        readiness_action_bins=np.asarray(rdy_acts, dtype=np.int64),
        readiness_enemy_bins=np.asarray(rdy_ens, dtype=np.int64),
        num_readiness_dist_bins=d_bins,
        rotation_step_indices=np.asarray(rot_steps, dtype=np.int32),
        rotation_action_bins=np.asarray(rot_acts, dtype=np.int64),
        rotation_enemy_bins=np.asarray(rot_ens, dtype=np.int64),
        num_rotation_bins=r_bins,
        clearing_step_indices=np.asarray(clr_steps, dtype=np.int32),
        clearing_action_bins=np.asarray(clr_acts, dtype=np.int64),
        clearing_enemy_bins=np.asarray(clr_ens, dtype=np.int64),
        num_clearing_threat_bins=c_bins,
        utility_step_indices=np.asarray(utl_steps, dtype=np.int32),
        utility_action_bins=np.asarray(utl_acts, dtype=np.int64),
        utility_enemy_bins=np.asarray(utl_ens, dtype=np.int64),
        num_utility_sector_bins=j_bins,
    )
