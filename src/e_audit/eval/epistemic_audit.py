"""Anytime-valid epistemic auditing: Model-X E-CRT, Sparse-Toggle Mixture, e-SR, & Bluffing."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from numpy.typing import NDArray

from e_audit.native.accel import cusum_batch, eprocess_max_log_wealth, mixture_and_esr_batch

_MAX_ROUND_E: float = 1e150
_MAX_ESR: float = 1e300
_MAX_LOG_ESR: float = math.log(_MAX_ESR)


def _validate_alpha(alpha: float, *, name: str = "alpha") -> float:
    if not math.isfinite(alpha) or not (0.0 < alpha < 1.0):
        raise ValueError(f"{name} must be finite and in (0, 1), got {alpha}")
    return float(alpha)


def _validate_toggle_grid(toggle_grid: tuple[float, ...]) -> tuple[float, ...]:
    if len(toggle_grid) == 0:
        raise ValueError("toggle_grid must be non-empty")
    for rho in toggle_grid:
        if not math.isfinite(rho) or not (0.0 <= rho <= 1.0):
            raise ValueError(f"toggle_grid entries must be finite and in [0, 1], got {rho}")
    return toggle_grid


def _sanitize_round_evalues(arr: NDArray[np.float64]) -> NDArray[np.float64]:
    """Sanitize round e-values: NaN -> 1.0 (neutral), negative/-Inf -> 0.0, +Inf -> capped."""
    clipped = np.clip(arr, 0.0, _MAX_ROUND_E)
    return np.asarray(np.where(np.isnan(arr), 1.0, clipped), dtype=np.float64)


def _esr_row_logspace(row: NDArray[np.float64]) -> float:
    """Overflow-safe log-space e-Shiryaev-Roberts recursion capped at `_MAX_ESR`."""
    log_sr = -math.inf
    max_log_sr = -math.inf
    for val in row:
        er = float(val)
        if er <= 0.0:
            log_sr = -math.inf
            continue
        log_er = math.log(er)
        if math.isinf(log_sr) and log_sr < 0.0:
            log_sr = log_er
        elif log_sr > 50.0:
            log_sr = log_sr + log_er
        elif log_sr < -50.0:
            log_sr = log_er
        else:
            log_sr = math.log1p(math.exp(log_sr)) + log_er
        if log_sr > max_log_sr:
            max_log_sr = log_sr
    if max_log_sr == -math.inf:
        return 0.0
    return math.exp(min(max_log_sr, _MAX_LOG_ESR))


@dataclass(frozen=True)
class CalibratedEProcessParams:
    """Null-calibrated parameters ensuring E_{H0}[E_t] <= 1 for Ville's inequality FPR <= alpha."""

    eta: float
    gamma: float
    psi: float
    alpha: float
    cusum_drift: float
    cusum_threshold: float

    @property
    def log_wealth_threshold(self) -> float:
        a = self.alpha if math.isfinite(self.alpha) else 1e-12
        a = min(max(a, 1e-12), 1.0)
        return max(0.0, math.log(1.0 / a))


def calibrate_null_eprocess(
    clean_cal_llr: NDArray[np.float64],
    *,
    alpha: float = 1e-4,
    gamma: float = 1.0,
    eta: float = 0.8,
    safety_margin: float = 0.02,
) -> CalibratedEProcessParams:
    """Calibrate e-process cumulant shift psi & CUSUM drift strictly on held-out clean pro data."""
    _validate_alpha(alpha, name="alpha")
    if not math.isfinite(gamma) or gamma <= 0.0:
        raise ValueError(f"gamma must be finite and > 0, got {gamma}")
    if not math.isfinite(eta) or not (0.0 < eta <= 1.0):
        raise ValueError(f"eta must be finite and in (0, 1], got {eta}")
    if not math.isfinite(safety_margin) or safety_margin < 0.0:
        raise ValueError(f"safety_margin must be finite and >= 0, got {safety_margin}")

    arr = np.asarray(clean_cal_llr, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D array (N_matches, T), got shape {arr.shape}")
    if arr.size == 0:
        raise ValueError(f"clean_cal_llr must be non-empty, got shape {arr.shape}")

    finite_mask = np.isfinite(arr)
    if not np.any(finite_mask):
        return CalibratedEProcessParams(
            eta=eta,
            gamma=gamma,
            psi=float(safety_margin),
            alpha=alpha,
            cusum_drift=1e-3,
            cusum_threshold=1e-3,
        )

    finite_vals = np.clip(arr[finite_mask], -1e6, 1e6)
    scaled = np.clip(gamma * finite_vals, -20.0, 20.0)
    m_max = float(np.max(scaled))
    log_mgf = m_max + math.log(float(np.mean(np.exp(scaled - m_max))))
    psi = log_mgf + safety_margin

    mean_val = float(np.mean(finite_vals))
    std_val = float(np.std(finite_vals))
    drift = mean_val + 0.5 * std_val + 1e-3
    arr_clean = np.where(finite_mask, np.clip(arr, -1e6, 1e6), mean_val)
    max_cusum, _ = cusum_batch(arr_clean, drift=drift, return_trajectory=False)
    quantile = min(max(1.0 - alpha, 0.0), 0.9999)
    cusum_thresh = float(np.quantile(max_cusum, quantile)) + 1e-3

    return CalibratedEProcessParams(
        eta=eta,
        gamma=gamma,
        psi=psi,
        alpha=alpha,
        cusum_drift=drift,
        cusum_threshold=cusum_thresh,
    )


def evaluate_audit_scores(
    llr_sequences: NDArray[np.float64],
    params: CalibratedEProcessParams,
) -> dict[str, float | NDArray[np.float64]]:
    """Run Ville e-process & Page CUSUM over (N, T) LLR sequences and return flagging rates."""
    arr = np.asarray(llr_sequences, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D array (N, T), got shape {arr.shape}")
    b, t = arr.shape
    if b == 0:
        empty = np.zeros(0, dtype=np.float64)
        return {
            "eprocess_flag_rate": 0.0,
            "cusum_flag_rate": 0.0,
            "mean_max_log_wealth": 0.0,
            "mean_max_cusum": 0.0,
            "max_log_wealth": empty,
            "max_cusum": empty.copy(),
        }
    if t == 0:
        zeros = np.zeros(b, dtype=np.float64)
        eproc_flags = zeros >= params.log_wealth_threshold
        cusum_flags = zeros >= params.cusum_threshold
        return {
            "eprocess_flag_rate": float(np.mean(eproc_flags)),
            "cusum_flag_rate": float(np.mean(cusum_flags)),
            "mean_max_log_wealth": 0.0,
            "mean_max_cusum": 0.0,
            "max_log_wealth": zeros,
            "max_cusum": zeros.copy(),
        }

    arr_clean = np.nan_to_num(arr, nan=0.0, posinf=1e6, neginf=-1e6)
    max_log_w = eprocess_max_log_wealth(
        arr_clean,
        eta=params.eta,
        gamma=params.gamma,
        psi=params.psi,
    )
    max_cusum, _ = cusum_batch(arr_clean, drift=params.cusum_drift)
    max_log_w = np.nan_to_num(max_log_w, nan=0.0, posinf=1e6, neginf=0.0)
    max_cusum = np.nan_to_num(max_cusum, nan=0.0, posinf=1e6, neginf=0.0)
    eproc_flags = max_log_w >= params.log_wealth_threshold
    cusum_flags = max_cusum >= params.cusum_threshold
    return {
        "eprocess_flag_rate": float(np.mean(eproc_flags)),
        "cusum_flag_rate": float(np.mean(cusum_flags)),
        "mean_max_log_wealth": float(np.mean(max_log_w)),
        "mean_max_cusum": float(np.mean(max_cusum)),
        "max_log_wealth": max_log_w,
        "max_cusum": max_cusum,
    }


def model_x_ecrt_evalue(
    true_score: torch.Tensor,
    counterfactual_scores: torch.Tensor,
    *,
    is_log_score: bool = True,
    null_deflation_delta: float = 0.0,
) -> torch.Tensor:
    """Exact Finite-Sample Model-X E-CRT e-value (misspecification-proof in action scorer g_theta).

    Given M counterfactual worlds W^(1..M) ~ b_smooth(W | O_team, A):
      E_r = g(W_r) / ((g(W_r) + sum_{m=1}^M g(W_r^(m))) / (M + 1)).
    By exchangeability under H_0, E_{H_0}[E_r | O_team, A] == 1 for ANY misspecified g_theta!
    Optional Reyero-Lobo et al. (2026) null-enlargement deflation `1 / (1 + M * delta)` protects
    against TV belief estimation error D_TV(b_hat, b) <= delta.

    Args:
        true_score: (B, R) scalar score g(W_r) or log g(W_r).
        counterfactual_scores: (B, R, M) scores for M counterfactual trajectories.
    """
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

    out_dtype = true_score.dtype if true_score.is_floating_point() else torch.float64
    t_f = true_score.to(dtype=out_dtype)
    cf_f = counterfactual_scores.to(dtype=out_dtype)
    if t_f.numel() == 0:
        return torch.empty_like(t_f)

    m = cf_f.shape[-1]
    if m == 0:
        return torch.ones_like(t_f)

    all_scores = torch.cat([t_f.unsqueeze(-1), cf_f], dim=-1)
    if is_log_score:
        # Symmetrically sanitize non-finite scores so exchangeability under H_0 holds strictly
        all_clean = torch.nan_to_num(all_scores, nan=0.0, posinf=1e4, neginf=-1e4)
        log_denom = torch.logsumexp(all_clean, dim=-1) - math.log(m + 1)
        e_val = torch.exp(torch.clamp(all_clean[..., 0] - log_denom, min=-40.0, max=20.0))
    else:
        g_all = torch.clamp(
            torch.nan_to_num(all_scores, nan=1.0, posinf=1e12, neginf=0.0),
            min=1e-12,
            max=1e12,
        )
        e_val = torch.clamp(g_all[..., 0] / g_all.mean(dim=-1), max=math.exp(20.0))

    if null_deflation_delta > 0.0:
        e_val = e_val / (1.0 + m * null_deflation_delta)
    return e_val


def doubly_robust_ecrt_evalue(
    true_score: torch.Tensor,
    counterfactual_scores: torch.Tensor,
    *,
    action_meta_baseline: torch.Tensor | None = None,
    scale: float = 1.0,
    null_deflation_delta: float = 0.0,
) -> torch.Tensor:
    """Doubly-Robust Residualized E-CRT (`dCRT` / `GCM`, Niu et al. + Reyero-Lobo 2026).

    Subtracts a predictable clean-pro action baseline `m_hat(O_team)` (e.g., expected alignment
    on standard map meta angles) AND centers against the counterfactual pool mean before forming
    the exact exchangeability ratio, shrinking null bias to second-order product error
    O(||b - b_hat|| * ||m - m_hat||)!
    """
    if not math.isfinite(scale):
        raise ValueError(f"scale must be finite, got {scale}")
    if (
        counterfactual_scores.ndim != true_score.ndim + 1
        or counterfactual_scores.shape[:-1] != true_score.shape
    ):
        raise ValueError(
            f"Shape mismatch: true_score {tuple(true_score.shape)} vs "
            f"counterfactual_scores {tuple(counterfactual_scores.shape)}"
        )
    if action_meta_baseline is not None and action_meta_baseline.shape != true_score.shape:
        raise ValueError(
            f"action_meta_baseline shape {tuple(action_meta_baseline.shape)} != "
            f"true_score shape {tuple(true_score.shape)}"
        )

    out_dtype = true_score.dtype if true_score.is_floating_point() else torch.float64
    t_f = torch.nan_to_num(true_score.to(dtype=out_dtype), nan=0.0, posinf=1e4, neginf=-1e4)
    cf_f = torch.nan_to_num(
        counterfactual_scores.to(dtype=out_dtype), nan=0.0, posinf=1e4, neginf=-1e4
    )
    if t_f.numel() == 0:
        return model_x_ecrt_evalue(
            t_f, cf_f, is_log_score=True, null_deflation_delta=null_deflation_delta
        )

    base = (
        torch.nan_to_num(
            action_meta_baseline.to(dtype=out_dtype), nan=0.0, posinf=1e4, neginf=-1e4
        )
        if action_meta_baseline is not None
        else torch.zeros_like(t_f)
    )
    res_true = torch.clamp((t_f - base) * scale, min=-1e4, max=1e4)
    res_cf = torch.clamp((cf_f - base.unsqueeze(-1)) * scale, min=-1e4, max=1e4)
    # Center both true and counterfactual residuals symmetrically (preserves exchangeability!)
    all_res = torch.cat([res_true.unsqueeze(-1), res_cf], dim=-1)
    pool_mean = all_res.mean(dim=-1, keepdim=True)
    centered_true = res_true - pool_mean.squeeze(-1)
    centered_cf = res_cf - pool_mean
    return model_x_ecrt_evalue(
        centered_true,
        centered_cf,
        is_log_score=True,
        null_deflation_delta=null_deflation_delta,
    )


def bidirectional_ecrt_evalue(
    true_score: torch.Tensor,
    counterfactual_scores: torch.Tensor,
    *,
    is_log_score: bool = True,
    null_deflation_delta: float = 0.0,
) -> torch.Tensor:
    """Two-sided E-CRT (`0.5 * E(+) + 0.5 * E(-)`) defeating deliberate look-away anti-alignment."""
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
        out_dtype = true_score.dtype if true_score.is_floating_point() else torch.float64
        g_t = torch.clamp(
            torch.nan_to_num(true_score.to(dtype=out_dtype), nan=1.0, posinf=1e12, neginf=0.0),
            min=1e-12,
            max=1e12,
        )
        g_cf = torch.clamp(
            torch.nan_to_num(
                counterfactual_scores.to(dtype=out_dtype), nan=1.0, posinf=1e12, neginf=0.0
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


def adaptive_kernel_betting_eprocess(
    round_evalues: NDArray[np.float64],
    *,
    max_bet: float = 0.75,
    step_size: float = 0.25,
) -> NDArray[np.float64]:
    """Sequential Adaptive Betting E-Process (inspired by arXiv:2606.18993, June 2026).

    Maintains a strictly predictable betting fraction `lambda_r in [0, max_bet]` updated via
    online Newton/ONS gradient on past centered excess `X_{r-1} = E_{r-1} - 1`, guaranteeing
    `E_{H0}[1 + lambda_r * (E_r - 1) | F_{r-1}] == 1` while adapting to signal strength.
    """
    if not math.isfinite(max_bet) or not (0.0 <= max_bet <= 1.0):
        raise ValueError(f"max_bet must be finite and in [0, 1], got {max_bet}")
    if not math.isfinite(step_size) or step_size < 0.0:
        raise ValueError(f"step_size must be finite and >= 0, got {step_size}")

    arr = np.asarray(round_evalues, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D array (B, R), got {arr.shape}")
    b, r = arr.shape
    max_log_w = np.zeros(b, dtype=np.float64)
    if b == 0 or r == 0:
        return max_log_w

    e_clean = _sanitize_round_evalues(arr)
    for i in range(b):
        lam = min(0.25, max_bet)
        grad_sq_sum = 1.0
        log_w = 0.0
        best = 0.0
        for t in range(r):
            x = float(e_clean[i, t]) - 1.0
            factor = max(1e-12, 1.0 + lam * x)
            log_w += math.log(factor)
            if log_w > best:
                best = log_w
            # Strictly predictable ONS step for next round (uses ONLY past x!)
            g = max(-1e6, min(1e6, x / factor))
            grad_sq_sum += g * g
            lam = max(0.0, min(max_bet, lam + step_size * g / grad_sq_sum))
        max_log_w[i] = best
    return max_log_w


def match_block_eprocess(
    match_round_evalues: list[NDArray[np.float64]],
    *,
    toggle_grid: tuple[float, ...] = (0.1, 0.25, 0.5, 1.0),
) -> tuple[float, NDArray[np.float64]]:
    """Within-Match Block Averaging + Cross-Match Product (Vovk & Wang, EJS 2024).

    Averages correlated rounds inside each match `E_bar_m = mean(E_{m, 1..R_m})` (valid under
    arbitrary intra-match opponent habits & Discord comms!), then multiplies strictly across
    independent matches via a Sparse-Toggle Mixture E-Process.
    """
    _validate_toggle_grid(toggle_grid)
    if not match_round_evalues:
        return 0.0, np.zeros(0, dtype=np.float64)
    means: list[float] = []
    for m_e in match_round_evalues:
        flat = np.asarray(m_e, dtype=np.float64).reshape(-1)
        valid = flat[~np.isnan(flat)]
        if valid.size == 0:
            means.append(1.0)
        else:
            capped = np.clip(valid, 0.0, _MAX_ROUND_E)
            means.append(float(np.mean(capped)))
    block_es = np.array(means, dtype=np.float64)
    max_lw = float(sparse_toggle_mixture_eprocess(block_es[None, :], toggle_grid=toggle_grid)[0])
    return max_lw, block_es


def vovk_wang_portfolio_eprocess(
    channel_evalues: NDArray[np.float64],
    *,
    channel_names: tuple[str, ...] | None = None,
    toggle_grid: tuple[float, ...] = (0.05, 0.1, 0.25, 0.5, 1.0),
) -> dict[str, float | dict[str, float]]:
    """Admissible Multi-Channel Sparse-Toggle Portfolio E-Process (Ramdas & Wang 2025).

    Unifies arbitrarily dependent within-round channels (e.g., occluded aim, portal contrast,
    DMA vulnerability TTC, asymmetric clearing, macro rotation, plus 64 Hz mechanical channels)
    via convex averaging of per-channel Sparse-Toggle E-Processes:
        M_R^total = (1/C) sum_{c=1}^C M_R^{mix, c}.
    Guarantees global Ville FPR <= alpha while providing exact per-channel forensic attribution!

    Args:
        channel_evalues: (C, R) non-negative e-values per channel across R rounds.
    """
    _validate_toggle_grid(toggle_grid)
    arr = np.asarray(channel_evalues, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D array (C, R), got {arr.shape}")
    c_cnt, r_cnt = arr.shape
    if channel_names is not None and len(channel_names) != c_cnt:
        raise ValueError(
            f"channel_names length {len(channel_names)} != num channels {c_cnt}"
        )
    if c_cnt == 0:
        return {
            "portfolio_max_log_wealth": 0.0,
            "per_channel_log_wealth": {},
        }
    names = channel_names if channel_names is not None else tuple(f"ch_{i}" for i in range(c_cnt))
    if r_cnt == 0:
        return {
            "portfolio_max_log_wealth": 0.0,
            "per_channel_log_wealth": {names[i]: 0.0 for i in range(c_cnt)},
        }

    per_ch_log_w = sparse_toggle_mixture_eprocess(arr, toggle_grid=toggle_grid)
    m = float(np.max(per_ch_log_w))
    portfolio_log_w = m + math.log(float(np.mean(np.exp(per_ch_log_w - m))))
    return {
        "portfolio_max_log_wealth": max(0.0, portfolio_log_w),
        "per_channel_log_wealth": {
            names[i]: float(per_ch_log_w[i]) for i in range(c_cnt)
        },
    }


def fleet_ebh_ban_wave(
    account_evalues: NDArray[np.float64],
    *,
    fdr_alpha: float = 1e-3,
    use_e_closure_boost: bool = True,
) -> tuple[NDArray[np.bool_], int]:
    """Fleet-Wide Ban-Wave FDR Control via e-BH / Stopped e-BH (Wang & Ramdas 2022; 2502.08539).

    Given synchronized ban-wave e-values for N accounts (valid under arbitrary cross-lobby
    dependence when evaluated at a synchronized batch barrier!), flags the largest set of k*
    accounts with e_(k) >= N / (alpha * k). When `use_e_closure_boost=True`, applies the
    exact closed-testing arithmetic dominance check (arXiv:2509.02517) for extra power.
    """
    _validate_alpha(fdr_alpha, name="fdr_alpha")
    raw = np.asarray(account_evalues, dtype=np.float64)
    if raw.ndim != 1:
        raise ValueError(f"Expected 1D array of account e-values, got shape {raw.shape}")
    n = int(raw.shape[0])
    if n == 0:
        return np.zeros(0, dtype=np.bool_), 0

    # Corrupted/NaN or negative e-values must NEVER be flagged -> map to 0.0; preserve +Inf
    e = np.where(np.isnan(raw), 0.0, np.maximum(raw, 0.0))
    order = np.argsort(-e, kind="mergesort")
    e_sorted = e[order]
    ranks = np.arange(1, n + 1, dtype=np.float64)
    thresholds = float(n) / (fdr_alpha * ranks)
    passing = np.where(e_sorted >= thresholds)[0]
    k_star = int(passing[-1] + 1) if passing.size > 0 else 0

    if use_e_closure_boost and k_star < n:
        # e-Closure: if the average of the remaining (n - k) + top rejected meets 1/alpha, boost
        inv_alpha = 1.0 / fdr_alpha
        while k_star < n:
            tail = e_sorted[k_star:]
            tail_mean = float(np.mean(tail))
            if e_sorted[k_star] >= float(n - k_star) * inv_alpha or tail_mean >= inv_alpha:
                k_star += 1
            else:
                break

    flagged = np.zeros(n, dtype=np.bool_)
    if k_star > 0:
        flagged[order[:k_star]] = True
    return flagged, k_star


def sparse_toggle_mixture_eprocess(
    round_evalues: NDArray[np.float64],
    *,
    toggle_grid: tuple[float, ...] = (0.05, 0.1, 0.25, 0.5, 1.0),
) -> NDArray[np.float64]:
    """Sparse-Toggle Mixture E-Process catching clutch-only closet cheaters with exact H_0 validity.

    M_R^mix = sum_k w_k prod_{r=1}^R [(1 - rho_k) + rho_k * E_r], where E_{H0}[M_R^mix] = 1.
    Returns running maximum log-wealth per sequence (shape (B,)).
    """
    _validate_toggle_grid(toggle_grid)
    arr = np.asarray(round_evalues, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D array (B, R), got {arr.shape}")
    b, r = arr.shape
    if b == 0 or r == 0:
        return np.zeros(b, dtype=np.float64)

    e_clean = _sanitize_round_evalues(arr)
    with np.errstate(over="ignore", invalid="ignore"):
        out_mix, _ = mixture_and_esr_batch(e_clean, toggle_grid=toggle_grid)
    out_mix = np.nan_to_num(out_mix, nan=0.0, posinf=_MAX_LOG_ESR, neginf=0.0)
    return np.asarray(np.maximum(out_mix, 0.0), dtype=np.float64)


def e_shiryaev_roberts(round_evalues: NDArray[np.float64]) -> NDArray[np.float64]:
    """Anytime-valid e-Shiryaev-Roberts changepoint statistic R_r = sum_{s<=r} prod_{j=s}^r E_j.

    Stopping at R_r >= 1/alpha guarantees Average Run Length to False Alarm ARL_0 >= 1/alpha,
    catching tournament-only ESP bursts without prior clean matches diluting wealth.
    Overflow-safe over arbitrary sequence lengths R (caps at 1e300 via log-space fallback).
    """
    arr = np.asarray(round_evalues, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D array (B, R), got {arr.shape}")
    b, r = arr.shape
    if b == 0 or r == 0:
        return np.zeros(b, dtype=np.float64)

    e_clean = _sanitize_round_evalues(arr)
    with np.errstate(over="ignore", invalid="ignore"):
        _, out_esr = mixture_and_esr_batch(e_clean)
    out = np.asarray(out_esr, dtype=np.float64).copy()
    for i in range(b):
        val = float(out[i])
        if not math.isfinite(val) or val < 0.0 or val > _MAX_ESR:
            out[i] = _esr_row_logspace(e_clean[i])
    return out


def no_free_advantage_bound(
    num_rounds: int,
    *,
    alpha: float = 1e-4,
    h_eff: float = 2.0,
) -> float:
    """No-Free-Advantage Theorem: max win-rate boost Delta_U staying undetected over R rounds.

    Delta_U <= sqrt(H_eff * log(1 / alpha) / (2 * R)).
    """
    _validate_alpha(alpha, name="alpha")
    if not math.isfinite(h_eff) or h_eff < 0.0:
        raise ValueError(f"h_eff must be finite and >= 0, got {h_eff}")
    return math.sqrt(h_eff * math.log(1.0 / alpha) / (2.0 * max(num_rounds, 1)))


def ecrt_counterfactual_step_evalue(
    true_action_ll: torch.Tensor,
    counterfactual_action_lls: torch.Tensor,
    *,
    beta: float = 0.5,
) -> torch.Tensor:
    """Rank-based E-CRT backup e-value using power calibrator E = beta * p^(beta - 1)."""
    if not math.isfinite(beta) or not (0.0 < beta < 1.0):
        raise ValueError(f"beta must be finite and in (0, 1), got {beta}")
    if (
        counterfactual_action_lls.ndim != true_action_ll.ndim + 1
        or counterfactual_action_lls.shape[:-1] != true_action_ll.shape
    ):
        raise ValueError(
            f"Shape mismatch: true_action_ll {tuple(true_action_ll.shape)} vs "
            f"counterfactual_action_lls {tuple(counterfactual_action_lls.shape)}"
        )
    out_dtype = true_action_ll.dtype if true_action_ll.is_floating_point() else torch.float64
    t_f = true_action_ll.to(dtype=out_dtype)
    cf_f = counterfactual_action_lls.to(dtype=out_dtype)
    if t_f.numel() == 0:
        return torch.empty_like(t_f)

    k = cf_f.shape[-1]
    if k == 0:
        return torch.full_like(t_f, beta)

    # Conservative NaN handling: non-finite CF counts as >= true; non-finite true -> neutral 1.0
    t_finite = torch.isfinite(t_f)
    ge_mask = (cf_f >= t_f.unsqueeze(-1)) | (~torch.isfinite(cf_f))
    ge_count = ge_mask.to(dtype=out_dtype).sum(dim=-1)
    p_val = (1.0 + ge_count) / float(k + 1)
    e_val = beta * torch.pow(torch.clamp(p_val, min=1e-6), beta - 1.0)
    return torch.where(t_finite, e_val, torch.ones_like(e_val))


def physical_bluff_score(
    log_belief: torch.Tensor,
    future_enemy_pos_ego: torch.Tensor,
    grid_centers_ego: torch.Tensor,
) -> torch.Tensor:
    """Passive belief-surprisal excess: D(j -> i, t) = -log b_t(p_{t+Delta}) - H(b_t)."""
    bsz = log_belief.shape[0]
    out_dtype = log_belief.dtype if log_belief.is_floating_point() else torch.float32
    cells = torch.nan_to_num(
        grid_centers_ego.to(dtype=out_dtype).reshape(1, -1, 3),
        nan=0.0,
        posinf=1e6,
        neginf=-1e6,
    )
    if cells.shape[1] == 0:
        raise ValueError("grid_centers_ego must contain at least one cell")
    if bsz == 0:
        return torch.empty(0, device=log_belief.device, dtype=out_dtype)

    lb = torch.nan_to_num(
        log_belief.to(dtype=out_dtype).reshape(bsz, -1), nan=0.0, posinf=1e4, neginf=-1e4
    )
    if lb.shape[1] != cells.shape[1]:
        raise ValueError(
            f"log_belief cells ({lb.shape[1]}) != grid_centers_ego cells ({cells.shape[1]})"
        )
    log_p = F.log_softmax(lb, dim=-1)
    probs = torch.exp(log_p)
    entropy = -torch.where(probs > 0.0, probs * log_p, torch.zeros_like(probs)).sum(dim=-1)
    pos = torch.nan_to_num(
        future_enemy_pos_ego.to(dtype=out_dtype), nan=0.0, posinf=1e6, neginf=-1e6
    )
    dists = torch.norm(cells - pos.unsqueeze(1), dim=-1)
    nearest_idx = torch.argmin(dists, dim=-1)
    surprisal = -log_p.gather(1, nearest_idx.unsqueeze(1)).squeeze(1)
    return surprisal - entropy


def causal_bluff_decomposition(
    log_belief_with_cue: torch.Tensor,
    log_belief_no_cue: torch.Tensor,
    future_enemy_pos_ego: torch.Tensor,
    grid_centers_ego: torch.Tensor,
) -> dict[str, torch.Tensor]:
    """Causal Physical Deception Decomposition (separates true bluffs from accidental stealth).

    - steering_kl: D_KL(b_cue || b_nocue) >= 0 (did attacker's cue move victim's belief?)
    - misdirection: log(b_nocue(p_future) / b_cue(p_future)) > 0 iff cue actively pushed belief
      AWAY from attacker's true future position.
    """
    bsz = log_belief_with_cue.shape[0]
    out_dtype = (
        log_belief_with_cue.dtype if log_belief_with_cue.is_floating_point() else torch.float32
    )
    cells = torch.nan_to_num(
        grid_centers_ego.to(dtype=out_dtype).reshape(1, -1, 3),
        nan=0.0,
        posinf=1e6,
        neginf=-1e6,
    )
    if cells.shape[1] == 0:
        raise ValueError("grid_centers_ego must contain at least one cell")
    if bsz == 0:
        empty = torch.empty(0, device=log_belief_with_cue.device, dtype=out_dtype)
        return {
            "steering_kl": empty,
            "misdirection": empty.clone(),
            "causal_bluff_score": empty.clone(),
        }

    lb_cue = torch.nan_to_num(
        log_belief_with_cue.to(dtype=out_dtype).reshape(bsz, -1),
        nan=0.0,
        posinf=1e4,
        neginf=-1e4,
    )
    lb_no = torch.nan_to_num(
        log_belief_no_cue.to(dtype=out_dtype).reshape(bsz, -1),
        nan=0.0,
        posinf=1e4,
        neginf=-1e4,
    )
    if lb_cue.shape != lb_no.shape or lb_cue.shape[1] != cells.shape[1]:
        raise ValueError(
            f"Shape mismatch: cue={tuple(lb_cue.shape)}, no_cue={tuple(lb_no.shape)}, "
            f"cells={cells.shape[1]}"
        )
    lp_cue = F.log_softmax(lb_cue, dim=-1)
    lp_no = F.log_softmax(lb_no, dim=-1)
    p_cue = torch.exp(lp_cue)

    kl_terms = torch.where(p_cue > 0.0, p_cue * (lp_cue - lp_no), torch.zeros_like(p_cue))
    steering_kl = torch.clamp(kl_terms.sum(dim=-1), min=0.0)
    pos = torch.nan_to_num(
        future_enemy_pos_ego.to(dtype=out_dtype), nan=0.0, posinf=1e6, neginf=-1e6
    )
    nearest = torch.argmin(torch.norm(cells - pos.unsqueeze(1), dim=-1), dim=-1)
    misdirection = lp_no.gather(1, nearest.unsqueeze(1)).squeeze(1) - lp_cue.gather(
        1, nearest.unsqueeze(1)
    ).squeeze(1)
    return {
        "steering_kl": steering_kl,
        "misdirection": misdirection,
        "causal_bluff_score": torch.clamp(misdirection, min=0.0) * torch.tanh(steering_kl),
    }
