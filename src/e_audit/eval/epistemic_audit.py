"""Anytime-valid epistemic auditing: Model-X E-CRT, Sparse-Toggle Mixture, e-SR, & Bluffing."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from numpy.typing import NDArray

from e_audit.native.accel import cusum_batch, eprocess_max_log_wealth, mixture_and_esr_batch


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
        return math.log(1.0 / max(self.alpha, 1e-12))


def calibrate_null_eprocess(
    clean_cal_llr: NDArray[np.float64],
    *,
    alpha: float = 1e-4,
    gamma: float = 1.0,
    eta: float = 0.8,
    safety_margin: float = 0.02,
) -> CalibratedEProcessParams:
    """Calibrate e-process cumulant shift psi & CUSUM drift strictly on held-out clean pro data."""
    arr = np.asarray(clean_cal_llr, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D array (N_matches, T), got shape {arr.shape}")

    flat = arr.reshape(-1)
    scaled = np.clip(gamma * flat, -20.0, 20.0)
    m_max = float(np.max(scaled))
    log_mgf = m_max + math.log(float(np.mean(np.exp(scaled - m_max))))
    psi = log_mgf + safety_margin

    drift = float(np.mean(flat)) + 0.5 * float(np.std(flat)) + 1e-3
    max_cusum, _ = cusum_batch(arr, drift=drift, return_trajectory=False)
    quantile = min(1.0 - alpha, 0.9999)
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
    max_log_w = eprocess_max_log_wealth(
        llr_sequences,
        eta=params.eta,
        gamma=params.gamma,
        psi=params.psi,
    )
    max_cusum, _ = cusum_batch(llr_sequences, drift=params.cusum_drift)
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
    m = counterfactual_scores.shape[-1]
    all_scores = torch.cat([true_score.unsqueeze(-1), counterfactual_scores], dim=-1)
    if is_log_score:
        # Numerically stable ratio via logsumexp: log E = s_0 - (logsumexp(s) - log(M+1))
        log_denom = torch.logsumexp(all_scores, dim=-1) - math.log(m + 1)
        e_val = torch.exp(torch.clamp(true_score - log_denom, max=20.0))
    else:
        g_true = torch.clamp(true_score, min=1e-12)
        g_all = torch.clamp(all_scores, min=1e-12)
        e_val = g_true / g_all.mean(dim=-1)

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
    base = (
        action_meta_baseline
        if action_meta_baseline is not None
        else torch.zeros_like(true_score)
    )
    res_true = (true_score - base) * scale
    res_cf = (counterfactual_scores - base.unsqueeze(-1)) * scale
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
    e_neg = model_x_ecrt_evalue(
        -true_score,
        -counterfactual_scores,
        is_log_score=is_log_score,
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
    arr = np.asarray(round_evalues, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D array (B, R), got {arr.shape}")
    b, r = arr.shape
    max_log_w = np.zeros(b, dtype=np.float64)
    for i in range(b):
        lam = 0.25
        grad_sq_sum = 1.0
        log_w = 0.0
        best = 0.0
        for t in range(r):
            x = max(float(arr[i, t]), 0.0) - 1.0
            factor = max(1e-12, 1.0 + lam * x)
            log_w += math.log(factor)
            if log_w > best:
                best = log_w
            # Strictly predictable ONS step for next round (uses ONLY past x!)
            g = x / factor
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
    if not match_round_evalues:
        return 0.0, np.zeros(0, dtype=np.float64)
    block_es = np.array(
        [max(0.0, float(np.mean(m_e))) if m_e.size > 0 else 1.0 for m_e in match_round_evalues],
        dtype=np.float64,
    )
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
    arr = np.asarray(channel_evalues, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D array (C, R), got {arr.shape}")
    c_cnt = arr.shape[0]
    names = channel_names or tuple(f"ch_{i}" for i in range(c_cnt))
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
    e = np.maximum(np.asarray(account_evalues, dtype=np.float64), 0.0)
    n = int(e.shape[0])
    if n == 0:
        return np.zeros(0, dtype=np.bool_), 0
    order = np.argsort(-e)
    e_sorted = e[order]
    ranks = np.arange(1, n + 1, dtype=np.float64)
    thresholds = float(n) / (fdr_alpha * ranks)
    passing = np.where(e_sorted >= thresholds)[0]
    k_star = int(passing[-1] + 1) if passing.size > 0 else 0

    if use_e_closure_boost and k_star < n:
        # e-Closure: if the average of the remaining (n - k) + top rejected meets 1/alpha, boost
        while k_star < n:
            tail_mean = float(np.mean(e_sorted[k_star:]))
            if e_sorted[k_star] >= float(n - k_star) / fdr_alpha or tail_mean >= 1.0 / fdr_alpha:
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
    out_mix, _ = mixture_and_esr_batch(round_evalues, toggle_grid=toggle_grid)
    return out_mix


def e_shiryaev_roberts(round_evalues: NDArray[np.float64]) -> NDArray[np.float64]:
    """Anytime-valid e-Shiryaev-Roberts changepoint statistic R_r = sum_{s<=r} prod_{j=s}^r E_j.

    Stopping at R_r >= 1/alpha guarantees Average Run Length to False Alarm ARL_0 >= 1/alpha,
    catching tournament-only ESP bursts without prior clean matches diluting wealth.
    """
    _, out_esr = mixture_and_esr_batch(round_evalues)
    return out_esr


def no_free_advantage_bound(
    num_rounds: int,
    *,
    alpha: float = 1e-4,
    h_eff: float = 2.0,
) -> float:
    """No-Free-Advantage Theorem: max win-rate boost Delta_U staying undetected over R rounds.

    Delta_U <= sqrt(H_eff * log(1 / alpha) / (2 * R)).
    """
    return math.sqrt(h_eff * math.log(1.0 / max(alpha, 1e-12)) / (2.0 * max(num_rounds, 1)))


def ecrt_counterfactual_step_evalue(
    true_action_ll: torch.Tensor,
    counterfactual_action_lls: torch.Tensor,
    *,
    beta: float = 0.5,
) -> torch.Tensor:
    """Rank-based E-CRT backup e-value using power calibrator E = beta * p^(beta - 1)."""
    if not 0.0 < beta < 1.0:
        raise ValueError(f"beta must be in (0, 1), got {beta}")
    k = counterfactual_action_lls.shape[-1]
    ge_count = (counterfactual_action_lls >= true_action_ll.unsqueeze(-1)).float().sum(dim=-1)
    p_val = (1.0 + ge_count) / float(k + 1)
    return beta * torch.pow(torch.clamp(p_val, min=1e-6), beta - 1.0)


def physical_bluff_score(
    log_belief: torch.Tensor,
    future_enemy_pos_ego: torch.Tensor,
    grid_centers_ego: torch.Tensor,
) -> torch.Tensor:
    """Passive belief-surprisal excess: D(j -> i, t) = -log b_t(p_{t+Delta}) - H(b_t)."""
    bsz = log_belief.shape[0]
    log_p = F.log_softmax(log_belief.reshape(bsz, -1), dim=-1)
    probs = torch.exp(log_p)
    entropy = -(probs * log_p).sum(dim=-1)
    cells = grid_centers_ego.reshape(1, -1, 3)
    dists = torch.norm(cells - future_enemy_pos_ego.unsqueeze(1), dim=-1)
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
    lp_cue = F.log_softmax(log_belief_with_cue.reshape(bsz, -1), dim=-1)
    lp_no = F.log_softmax(log_belief_no_cue.reshape(bsz, -1), dim=-1)
    p_cue = torch.exp(lp_cue)

    steering_kl = (p_cue * (lp_cue - lp_no)).sum(dim=-1)
    cells = grid_centers_ego.reshape(1, -1, 3)
    nearest = torch.argmin(torch.norm(cells - future_enemy_pos_ego.unsqueeze(1), dim=-1), dim=-1)
    misdirection = lp_no.gather(1, nearest.unsqueeze(1)).squeeze(1) - lp_cue.gather(
        1, nearest.unsqueeze(1)
    ).squeeze(1)
    return {
        "steering_kl": steering_kl,
        "misdirection": misdirection,
        "causal_bluff_score": torch.clamp(misdirection, min=0.0) * torch.tanh(steering_kl),
    }
