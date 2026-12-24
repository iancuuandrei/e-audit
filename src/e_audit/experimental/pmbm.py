"""[EXPERIMENTAL] Exact 5!-Enumerated Rao-Blackwellized PMBM Filter for 0..5 Enemies.

Quarantined outside the default Path A pipeline (Path A uses `EnemyWorldNet` exact S_5
permanent coupling). Includes the single-pass sanitization fix on native fallback.
"""

from __future__ import annotations

import itertools
import math

import numpy as np
from numpy.typing import NDArray

from e_audit.native.accel import pmbm_exact5_batch

MODE_NAMES: tuple[str, ...] = ("still", "walk", "run")
MODE_EMITS_FOOTSTEP: NDArray[np.float64] = np.array([0.0, 0.0, 0.92], dtype=np.float64)

_IMPOSSIBLE_LOG_LIK: float = -1e30
_FINITE_LOG_LIK_BOUND: float = 1e6


def _sanitize_log_lik(arr: NDArray[np.float64]) -> NDArray[np.float64]:
    raw = np.asarray(arr, dtype=np.float64)
    is_nan = np.isnan(raw)
    is_neginf = np.isneginf(raw)
    is_posinf = np.isposinf(raw)
    finite_clipped = np.clip(
        np.where(np.isfinite(raw), raw, 0.0),
        -_FINITE_LOG_LIK_BOUND,
        _FINITE_LOG_LIK_BOUND,
    )
    out = np.where(is_posinf, _FINITE_LOG_LIK_BOUND, finite_clipped)
    out = np.where(is_nan | is_neginf, _IMPOSSIBLE_LOG_LIK, out)
    return np.ascontiguousarray(out, dtype=np.float64)


class Exact5PMBMFilter:
    """Exact permutation-enumerated multi-enemy association + 3-mode IMM silence filter."""

    def __init__(self, max_enemies: int = 5) -> None:
        if not 1 <= max_enemies <= 5:
            raise ValueError(f"max_enemies must be in [1, 5], got {max_enemies}")
        self.max_enemies = max_enemies
        self.perms: dict[int, NDArray[np.int32]] = {
            n: np.asarray(list(itertools.permutations(range(n))), dtype=np.int32)
            for n in range(1, max_enemies + 1)
        }
        self.mode_trans = np.array(
            [
                [0.82, 0.10, 0.08],
                [0.12, 0.76, 0.12],
                [0.08, 0.14, 0.78],
            ],
            dtype=np.float64,
        )

    def _exact_from_sanitized(
        self, ll: NDArray[np.float64]
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        n = int(ll.shape[0])
        perms = self.perms[n]
        n_perms = perms.shape[0]
        rows = np.arange(n)[None, :]
        perm_log_w = np.sum(ll[rows, perms], axis=1)
        m = float(np.max(perm_log_w))
        if not math.isfinite(m) or m <= _IMPOSSIBLE_LOG_LIK * 0.5:
            perm_probs = np.full(n_perms, 1.0 / float(n_perms), dtype=np.float64)
        else:
            shifted = np.clip(perm_log_w - m, -700.0, 0.0)
            weights = np.exp(shifted)
            total = float(np.sum(weights))
            perm_probs = (
                np.asarray(weights / total, dtype=np.float64)
                if (math.isfinite(total) and total > 0.0)
                else np.full(n_perms, 1.0 / float(n_perms), dtype=np.float64)
            )
        marginal = np.zeros((n, n), dtype=np.float64)
        for p_idx in range(n_perms):
            w = float(perm_probs[p_idx])
            if w == 0.0:
                continue
            for i in range(n):
                marginal[i, int(perms[p_idx, i])] += w
        return perm_probs, marginal

    def exact_association_posteriors(
        self,
        log_lik_matrix: NDArray[np.float64],
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        raw = np.asarray(log_lik_matrix, dtype=np.float64)
        if raw.ndim != 2 or raw.shape[0] != raw.shape[1]:
            raise ValueError(
                f"Expected square 2D (N, N) with 1 <= N <= {self.max_enemies}, got {raw.shape}"
            )
        n = int(raw.shape[0])
        if not (1 <= n <= self.max_enemies):
            raise ValueError(
                f"Expected square (N, N) with 1 <= N <= {self.max_enemies}, got {raw.shape}"
            )
        return self._exact_from_sanitized(_sanitize_log_lik(raw))

    def exact_association_marginals_batch(
        self,
        log_lik_batch: NDArray[np.float64],
        *,
        use_native: bool = True,
    ) -> NDArray[np.float64]:
        raw = np.asarray(log_lik_batch, dtype=np.float64)
        if raw.ndim != 3 or raw.shape[1] != raw.shape[2]:
            raise ValueError(
                f"Expected (B, N, N) with 1 <= N <= {self.max_enemies}, got {raw.shape}"
            )
        b, n, _ = raw.shape
        if not (1 <= n <= self.max_enemies):
            raise ValueError(
                f"Expected (B, N, N) with 1 <= N <= {self.max_enemies}, got {raw.shape}"
            )
        if b == 0:
            return np.empty((0, n, n), dtype=np.float64)

        sanitized = _sanitize_log_lik(raw)
        if use_native:
            res = pmbm_exact5_batch(sanitized, use_native=True)
            if res is not None and np.all(np.isfinite(res)):
                row_sums = np.sum(res, axis=-1)
                col_sums = np.sum(res, axis=-2)
                if np.allclose(row_sums, 1.0, atol=1e-6) and np.allclose(col_sums, 1.0, atol=1e-6):
                    return res

        # Single-pass fallback on already-sanitized slices (fixes double-sanitization bug!)
        out = np.empty((b, n, n), dtype=np.float64)
        for i in range(b):
            _, out[i] = self._exact_from_sanitized(sanitized[i])
        return out

    def update_imm_mode_with_silence(
        self,
        prev_mode_probs: NDArray[np.float64],
        *,
        footstep_heard: bool,
        audibility_prob: float,
    ) -> NDArray[np.float64]:
        prev = np.asarray(prev_mode_probs, dtype=np.float64)
        if prev.shape != (3,):
            raise ValueError(f"Expected prev_mode_probs shape (3,), got {prev.shape}")
        prev = np.maximum(np.nan_to_num(prev, nan=0.0, posinf=0.0, neginf=0.0), 0.0)
        prev_sum = float(np.sum(prev))
        prev = (
            prev / prev_sum
            if (math.isfinite(prev_sum) and prev_sum > 1e-12)
            else np.full(3, 1.0 / 3.0)
        )

        prior = prev @ self.mode_trans
        aud = float(audibility_prob)
        p_aud = 0.0 if math.isnan(aud) else max(0.0, min(1.0, aud))
        p_emit = p_aud * MODE_EMITS_FOOTSTEP
        lik = p_emit if footstep_heard else (1.0 - p_emit)
        post = prior * np.maximum(lik, 1e-9)
        total = float(np.sum(post))
        if total <= 1e-12 or not math.isfinite(total):
            return np.full(3, 1.0 / 3.0, dtype=np.float64)
        return np.asarray(post / total, dtype=np.float64)
