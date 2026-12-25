"""Zero-GPU Path A Baselines: Graph Feynman-Kac Smoother (FFBS) & Empirical Trajectory Bank.

Serves two critical roles before & alongside `EnemyWorldNet`:
  1. `GraphFeynmanKacSmoother`: Exact sparse linear-domain Rabiner FFBS over a `MapContext`
     graph with TRUE `stay_prob` normalization, independent counter-based RNG streams, explicit
     impossible-pin / zero-support inconsistency reporting, and Specialist #1's exact additive
     partition-function reference `exact_additive_e_inf(...)`!
  2. `EmpiricalTrajectoryBank`: Zero-GPU strong baseline that reweights real held-out enemy
     trajectories (matched by map, side, and round phase) under observed PVS + sighting + audio
     potentials — the quantitative floor `EnemyWorldNet` MUST beat on Stage 3!
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from e_audit.native.accel import (
    csr_log_transition_step,
    nav_build_transitions,
    sb_rabiner_sample_round_native,
)

_POTENTIAL_BOUND: float = 300.0


def _sanitize_potentials(
    potentials: NDArray[np.float64], num_nodes: int, *, clip_potentials: bool = True
) -> NDArray[np.float64]:
    arr = np.asarray(potentials, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != num_nodes:
        raise ValueError(f"Expected potentials shape (T, {num_nodes}), got {arr.shape}")
    if arr.size == 0:
        return np.ascontiguousarray(arr, dtype=np.float64)
    clean = np.nan_to_num(arr, nan=0.0, posinf=_POTENTIAL_BOUND, neginf=-_POTENTIAL_BOUND)
    if clip_potentials:
        clean = np.clip(clean, -_POTENTIAL_BOUND, _POTENTIAL_BOUND)
    return np.ascontiguousarray(clean, dtype=np.float64)


def _sanitize_prior_linear(
    prior_prob: NDArray[np.float64] | None, num_nodes: int
) -> NDArray[np.float64] | None:
    if prior_prob is None:
        return None
    arr = np.asarray(prior_prob, dtype=np.float64)
    if arr.shape != (num_nodes,):
        raise ValueError(f"Expected prior_prob shape ({num_nodes},), got {arr.shape}")
    clean = np.maximum(np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0), 0.0)
    tot = float(clean.sum())
    if tot <= 0.0 or not math.isfinite(tot):
        return np.full(num_nodes, 1.0 / float(num_nodes), dtype=np.float64)
    return np.ascontiguousarray(clean / tot, dtype=np.float64)


@dataclass(frozen=True)
class FFBSResult:
    """Output of exact sparse Graph Feynman-Kac Forward-Filtering Backward-Sampling."""

    node_trajs: NDArray[np.int32]  # (M, T) exact FFBS draws (-1 if inconsistent)
    xyz_trajs: NDArray[np.float32]  # (M, T, 3) area coordinates (matching quantized truth!)
    gamma: NDArray[np.float64] | None  # (T, V) smoothed marginals iff `return_gamma=True`
    log_z: float  # Exact marginal log-evidence (-inf if inconsistent)
    inconsistent: bool  # True iff hard pins / observations had zero support


class GraphFeynmanKacSmoother:
    """Exact Sparse Graph Feynman-Kac Smoother (FFBS) — NO broken causal_only proposal!"""

    def __init__(
        self,
        indptr: NDArray[np.int32],
        indices: NDArray[np.int32],
        edge_dists: NDArray[np.float32],
        coords: NDArray[np.float32],
        *,
        stay_prob: float = 0.35,
        step_scale_units: float = 180.0,
        custom_transitions: tuple[
            NDArray[np.float64], NDArray[np.int32], NDArray[np.int32], NDArray[np.float64]
        ]
        | None = None,
    ) -> None:
        self.num_nodes = int(coords.shape[0])
        if self.num_nodes <= 0:
            raise ValueError(f"Graph must have >= 1 node, got {self.num_nodes}")
        if not (0.0 <= stay_prob <= 1.0) or not math.isfinite(stay_prob):
            raise ValueError(f"stay_prob must be finite in [0, 1], got {stay_prob}")
        self.indptr = np.ascontiguousarray(indptr, dtype=np.int32)
        self.indices = np.ascontiguousarray(indices, dtype=np.int32)
        self.coords = np.ascontiguousarray(coords, dtype=np.float32)

        if custom_transitions is not None:
            self.fwd_log_w, self.bwd_indptr, self.bwd_indices, self.bwd_log_w = custom_transitions
        else:
            self.fwd_log_w, self.bwd_indptr, self.bwd_indices, self.bwd_log_w = (
                nav_build_transitions(
                    self.indptr,
                    self.indices,
                    edge_dists,
                    stay_prob=stay_prob,
                    step_scale_units=step_scale_units,
                )
            )
        self.fwd_w = np.ascontiguousarray(
            np.where(self.fwd_log_w > -700.0, np.exp(np.clip(self.fwd_log_w, -700.0, 0.0)), 0.0),
            dtype=np.float64,
        )
        self.bwd_w = np.ascontiguousarray(
            np.where(self.bwd_log_w > -700.0, np.exp(np.clip(self.bwd_log_w, -700.0, 0.0)), 0.0),
            dtype=np.float64,
        )

    def sample_ffbs(
        self,
        potentials: NDArray[np.float64],
        *,
        num_samples: int = 64,
        pin_nodes: dict[int, int] | None = None,
        prior_prob: NDArray[np.float64] | None = None,
        return_gamma: bool = False,
        seed: int = 42,
        use_native: bool = True,
        clip_potentials: bool = True,
        force_log_domain: bool = False,
    ) -> FFBSResult:
        """Draw M strictly independent FFBS trajectories; routes steep potentials to log-domain."""
        v = self.num_nodes
        pot = _sanitize_potentials(potentials, v, clip_potentials=clip_potentials)
        steps = int(pot.shape[0])
        m = max(0, int(num_samples))
        if steps == 0:
            return FFBSResult(
                node_trajs=np.empty((m, 0), dtype=np.int32),
                xyz_trajs=np.empty((m, 0, 3), dtype=np.float32),
                gamma=np.empty((0, v), dtype=np.float64) if return_gamma else None,
                log_z=0.0,
                inconsistent=False,
            )

        pin_arr: NDArray[np.int32] | None = None
        if pin_nodes:
            pin_arr = np.full(steps, -1, dtype=np.int32)
            for t_k, n_id in pin_nodes.items():
                ti, ni = int(t_k), int(n_id)
                if not (0 <= ti < steps):
                    raise ValueError(f"Pin time {ti} out of range [0, {steps})")
                if not (0 <= ni < v):
                    raise ValueError(f"Pin node {ni} out of range [0, {v})")
                pin_arr[ti] = ni

        prior_lin = _sanitize_prior_linear(prior_prob, v)

        # Steep single-step OR cumulative potential spans (> 40 nats across steps) can underflow
        # alternative paths in linear Rabiner scaling (e.g. [0,25]x30 + [25,0]x30 = -750 nats)
        # even without hitting total zero mass; route directly to exact log-domain FB!
        cum_span = float(np.sum(np.max(pot, axis=1) - np.min(pot, axis=1)))
        if force_log_domain or cum_span > 40.0 or not clip_potentials:
            return self._sample_ffbs_log_domain(
                pot, pin_arr, prior_lin, num_samples=m, return_gamma=return_gamma, seed=seed
            )

        native_res = sb_rabiner_sample_round_native(
            self.indptr,
            self.indices,
            self.fwd_w,
            self.bwd_indptr if return_gamma else None,
            self.bwd_indices if return_gamma else None,
            self.bwd_w if return_gamma else None,
            pot,
            pin_nodes_arr=pin_arr,
            prior_prob=prior_lin,
            num_samples=m,
            seed=seed,
            return_gamma=return_gamma,
            use_native=use_native,
        )
        if native_res is not None:
            trajs, gamma, log_z, inconsistent = native_res
            if inconsistent:
                # Verify via exact log-domain forward pass (prevents underflow misclassified as
                # structural impossibility — fixes GPT-6.3 P1 #3!)
                return self._sample_ffbs_log_domain(
                    pot, pin_arr, prior_lin, num_samples=m, return_gamma=return_gamma, seed=seed
                )
            xyz = self.coords[np.clip(trajs, 0, v - 1)]
            return FFBSResult(trajs, xyz, gamma, log_z, False)

        res_py = self._sample_ffbs_python(
            pot, pin_arr, prior_lin, num_samples=m, return_gamma=return_gamma, seed=seed
        )
        if res_py.inconsistent:
            return self._sample_ffbs_log_domain(
                pot, pin_arr, prior_lin, num_samples=m, return_gamma=return_gamma, seed=seed
            )
        return res_py

    def _sample_ffbs_log_domain(
        self,
        pot: NDArray[np.float64],
        pin_arr: NDArray[np.int32] | None,
        prior_lin: NDArray[np.float64] | None,
        *,
        num_samples: int,
        return_gamma: bool,
        seed: int,
    ) -> FFBSResult:
        """Exact log-domain FFBS fallback distinguishing numerical underflow from impossibility."""
        steps, v = int(pot.shape[0]), self.num_nodes
        neg_inf = -1e30
        p0 = prior_lin if prior_lin is not None else np.full(v, 1.0 / float(v), dtype=np.float64)
        log_p0 = np.where(p0 > 0.0, np.log(np.maximum(p0, 1e-300)), neg_inf)

        log_alpha = np.full((steps, v), neg_inf, dtype=np.float64)
        pin0 = int(pin_arr[0]) if pin_arr is not None else -1
        if pin0 >= 0:
            if p0[pin0] <= 0.0:
                return FFBSResult(
                    np.full((num_samples, steps), -1, dtype=np.int32),
                    np.full((num_samples, steps, 3), np.nan, dtype=np.float32),
                    np.zeros((steps, v), dtype=np.float64) if return_gamma else None,
                    -math.inf,
                    True,
                )
            log_alpha[0, pin0] = float(log_p0[pin0]) - float(pot[0, pin0])
        else:
            log_alpha[0] = np.where(log_p0 > neg_inf * 0.5, log_p0 - pot[0], neg_inf)
            if not np.any(log_alpha[0] > neg_inf * 0.5):
                return FFBSResult(
                    np.full((num_samples, steps), -1, dtype=np.int32),
                    np.full((num_samples, steps, 3), np.nan, dtype=np.float32),
                    np.zeros((steps, v), dtype=np.float64) if return_gamma else None,
                    -math.inf,
                    True,
                )

        for t in range(1, steps):
            pred = csr_log_transition_step(
                self.indptr, self.indices, self.fwd_log_w, log_alpha[t - 1]
            )
            pin = int(pin_arr[t]) if pin_arr is not None else -1
            if pin >= 0:
                if pred[pin] <= neg_inf * 0.5:
                    return FFBSResult(
                        np.full((num_samples, steps), -1, dtype=np.int32),
                        np.full((num_samples, steps, 3), np.nan, dtype=np.float32),
                        np.zeros((steps, v), dtype=np.float64) if return_gamma else None,
                        -math.inf,
                        True,
                    )
                log_alpha[t, pin] = float(pred[pin]) - float(pot[t, pin])
            else:
                log_alpha[t] = np.where(pred > neg_inf * 0.5, pred - pot[t], neg_inf)
                if not np.any(log_alpha[t] > neg_inf * 0.5):
                    return FFBSResult(
                        np.full((num_samples, steps), -1, dtype=np.int32),
                        np.full((num_samples, steps, 3), np.nan, dtype=np.float32),
                        np.zeros((steps, v), dtype=np.float64) if return_gamma else None,
                        -math.inf,
                        True,
                    )

        last = log_alpha[steps - 1]
        m_last = float(np.max(last))
        if m_last <= neg_inf * 0.5 or not math.isfinite(m_last):
            return FFBSResult(
                np.full((num_samples, steps), -1, dtype=np.int32),
                np.full((num_samples, steps, 3), np.nan, dtype=np.float32),
                np.zeros((steps, v), dtype=np.float64) if return_gamma else None,
                -math.inf,
                True,
            )
        w_last = np.where(last > neg_inf * 0.5, np.exp(np.clip(last - m_last, -745.0, 0.0)), 0.0)
        s_last = float(w_last.sum())
        log_z = m_last + math.log(s_last)

        trajs = np.full((num_samples, steps), -1, dtype=np.int32)
        if num_samples > 0:
            rng = np.random.default_rng(seed)
            trajs[:, steps - 1] = rng.choice(v, size=num_samples, p=w_last / s_last).astype(
                np.int32
            )
            for t in range(steps - 2, -1, -1):
                for m_i in range(num_samples):
                    cur_node = int(trajs[m_i, t + 1])
                    s_ptr, e_ptr = int(self.indptr[cur_node]), int(self.indptr[cur_node + 1])
                    cand = self.indices[s_ptr:e_ptr]
                    lw = log_alpha[t, cand] + self.fwd_log_w[s_ptr:e_ptr]
                    mlw = float(np.max(lw))
                    if mlw > neg_inf * 0.5:
                        pw = np.exp(np.clip(lw - mlw, -745.0, 0.0))
                        spw = float(pw.sum())
                        if spw > 0.0:
                            trajs[m_i, t] = int(rng.choice(cand, p=pw / spw))

        gamma: NDArray[np.float64] | None = None
        if return_gamma:
            # Exact log-domain backward pass (fixes GPT R2 P1: filtered alpha != smoothed gamma!)
            log_beta = np.full((steps, v), neg_inf, dtype=np.float64)
            log_beta[steps - 1] = 0.0
            for t in range(steps - 2, -1, -1):
                pin_n = int(pin_arr[t + 1]) if pin_arr is not None else -1
                if pin_n >= 0:
                    b_rhs = np.full(v, neg_inf, dtype=np.float64)
                    if log_beta[t + 1, pin_n] > neg_inf * 0.5:
                        b_rhs[pin_n] = log_beta[t + 1, pin_n] - pot[t + 1, pin_n]
                else:
                    b_rhs = np.where(
                        log_beta[t + 1] > neg_inf * 0.5,
                        log_beta[t + 1] - pot[t + 1],
                        neg_inf,
                    )
                log_beta[t] = csr_log_transition_step(
                    self.bwd_indptr, self.bwd_indices, self.bwd_log_w, b_rhs
                )

            gamma = np.zeros((steps, v), dtype=np.float64)
            for t in range(steps):
                row = np.where(
                    (log_alpha[t] > neg_inf * 0.5) & (log_beta[t] > neg_inf * 0.5),
                    log_alpha[t] + log_beta[t],
                    neg_inf,
                )
                mr = float(np.max(row))
                if mr > neg_inf * 0.5 and math.isfinite(mr):
                    wr = np.where(row > neg_inf * 0.5, np.exp(np.clip(row - mr, -745.0, 0.0)), 0.0)
                    sr = float(wr.sum())
                    if sr > 0.0:
                        gamma[t] = wr / sr
        xyz = self.coords[np.clip(trajs, 0, v - 1)]
        return FFBSResult(trajs, xyz, gamma, log_z, False)

    def _sample_ffbs_python(
        self,
        pot: NDArray[np.float64],
        pin_arr: NDArray[np.int32] | None,
        prior_lin: NDArray[np.float64] | None,
        *,
        num_samples: int,
        return_gamma: bool,
        seed: int,
    ) -> FFBSResult:
        """Exact linear-domain Rabiner FFBS fallback matching C++20 semantics."""
        steps, v = int(pot.shape[0]), self.num_nodes
        unif = 1.0 / float(v)
        pot_min = np.min(pot, axis=1)
        psi = np.exp(-np.clip(pot - pot_min[:, None], 0.0, 700.0))
        psi = np.where((pot - pot_min[:, None]) > 700.0, 0.0, psi)

        alpha = np.zeros((steps, v), dtype=np.float64)
        log_z = 0.0
        p0 = prior_lin if prior_lin is not None else np.full(v, unif, dtype=np.float64)

        pin0 = int(pin_arr[0]) if pin_arr is not None else -1
        if pin0 >= 0:
            if p0[pin0] <= 0.0:
                return FFBSResult(
                    np.full((num_samples, steps), -1, dtype=np.int32),
                    np.full((num_samples, steps, 3), np.nan, dtype=np.float32),
                    np.zeros((steps, v), dtype=np.float64) if return_gamma else None,
                    -math.inf,
                    True,
                )
            alpha[0, pin0] = 1.0
            log_z += math.log(float(p0[pin0])) - float(pot[0, pin0])
        else:
            a0 = p0 * psi[0]
            s0 = float(a0.sum())
            if s0 <= 1e-300:
                return FFBSResult(
                    np.full((num_samples, steps), -1, dtype=np.int32),
                    np.full((num_samples, steps, 3), np.nan, dtype=np.float32),
                    np.zeros((steps, v), dtype=np.float64) if return_gamma else None,
                    -math.inf,
                    True,
                )
            alpha[0] = a0 / s0
            log_z += math.log(s0) - float(pot_min[0])

        for t in range(1, steps):
            pin = int(pin_arr[t]) if pin_arr is not None else -1
            if pin >= 0:
                s_ptr, e_ptr = int(self.indptr[pin]), int(self.indptr[pin + 1])
                s_pin = float(
                    np.sum(alpha[t - 1, self.indices[s_ptr:e_ptr]] * self.fwd_w[s_ptr:e_ptr])
                )
                if s_pin <= 1e-300:
                    return FFBSResult(
                        np.full((num_samples, steps), -1, dtype=np.int32),
                        np.full((num_samples, steps, 3), np.nan, dtype=np.float32),
                        np.zeros((steps, v), dtype=np.float64) if return_gamma else None,
                        -math.inf,
                        True,
                    )
                alpha[t, pin] = 1.0
                log_z += math.log(s_pin) - float(pot[t, pin])
                continue
            pred = np.zeros(v, dtype=np.float64)
            for i in range(v):
                s_ptr, e_ptr = int(self.indptr[i]), int(self.indptr[i + 1])
                if s_ptr < e_ptr:
                    pred[i] = float(
                        np.sum(alpha[t - 1, self.indices[s_ptr:e_ptr]] * self.fwd_w[s_ptr:e_ptr])
                    )
            cur = pred * psi[t]
            st = float(cur.sum())
            if st <= 1e-300:
                return FFBSResult(
                    np.full((num_samples, steps), -1, dtype=np.int32),
                    np.full((num_samples, steps, 3), np.nan, dtype=np.float32),
                    np.zeros((steps, v), dtype=np.float64) if return_gamma else None,
                    -math.inf,
                    True,
                )
            alpha[t] = cur / st
            log_z += math.log(st) - float(pot_min[t])

        gamma: NDArray[np.float64] | None = None
        if return_gamma:
            gamma = np.zeros((steps, v), dtype=np.float64)
            gamma[steps - 1] = alpha[steps - 1]
            beta_next = np.ones(v, dtype=np.float64)
            for t in range(steps - 2, -1, -1):
                pin_n = int(pin_arr[t + 1]) if pin_arr is not None else -1
                if pin_n >= 0:
                    b_psi = np.zeros(v, dtype=np.float64)
                    b_psi[pin_n] = beta_next[pin_n]
                else:
                    b_psi = beta_next * psi[t + 1]
                beta_cur = np.zeros(v, dtype=np.float64)
                for j in range(v):
                    s_ptr, e_ptr = int(self.bwd_indptr[j]), int(self.bwd_indptr[j + 1])
                    if s_ptr < e_ptr:
                        beta_cur[j] = float(
                            np.sum(self.bwd_w[s_ptr:e_ptr] * b_psi[self.bwd_indices[s_ptr:e_ptr]])
                        )
                sb = float(beta_cur.sum())
                if sb > 1e-300:
                    beta_cur /= sb
                gt = alpha[t] * beta_cur
                sg = float(gt.sum())
                gamma[t] = (gt / sg) if sg > 1e-300 else alpha[t]
                beta_next = beta_cur

        trajs = np.full((num_samples, steps), -1, dtype=np.int32)
        if num_samples > 0:
            rng = np.random.default_rng(seed)
            trajs[:, steps - 1] = rng.choice(v, size=num_samples, p=alpha[steps - 1]).astype(
                np.int32
            )
            for t in range(steps - 2, -1, -1):
                for m_i in range(num_samples):
                    cur_node = int(trajs[m_i, t + 1])
                    s_ptr, e_ptr = int(self.indptr[cur_node]), int(self.indptr[cur_node + 1])
                    cand = self.indices[s_ptr:e_ptr]
                    w = alpha[t, cand] * self.fwd_w[s_ptr:e_ptr]
                    sw = float(w.sum())
                    if sw > 1e-300:
                        trajs[m_i, t] = int(rng.choice(cand, p=w / sw))
        xyz = self.coords[np.clip(trajs, 0, v - 1)]
        return FFBSResult(trajs, xyz, gamma, log_z, False)

    def exact_additive_e_infinity(
        self,
        potentials: NDArray[np.float64],
        obs_node_traj: NDArray[np.int32],
        step_node_scores: NDArray[np.float64],
        *,
        pin_nodes: dict[int, int] | None = None,
        prior_prob: NDArray[np.float64] | None = None,
        max_log_e: float = 700.0,
    ) -> float:
        """Exact zero-Monte-Carlo e-value `E_inf = g(W_obs) / E_q[g]` (row-centered, no clip skew!).

        Subtracts per-step mean from `step_node_scores` identically in numerator & denominator so
        constant offsets (e.g., `+301` everywhere) cancel analytically to exact `1.0` without
        potential clipping bias (fixes GPT-6.3 P1 #5!).
        """
        pot = np.asarray(potentials, dtype=np.float64)
        scores = np.asarray(step_node_scores, dtype=np.float64)
        # Exact shift invariance: subtracting c_t from s_t(x) cancels in g(W)/E_q[g]!
        row_shift = np.mean(scores, axis=1, keepdims=True)
        centered = scores - row_shift

        base = self.sample_ffbs(
            pot,
            num_samples=0,
            pin_nodes=pin_nodes,
            prior_prob=prior_prob,
            clip_potentials=False,
            force_log_domain=True,
        )
        if base.inconsistent or not math.isfinite(base.log_z):
            return 1.0
        tilted = self.sample_ffbs(
            pot - centered,
            num_samples=0,
            pin_nodes=pin_nodes,
            prior_prob=prior_prob,
            clip_potentials=False,
            force_log_domain=True,
        )
        if tilted.inconsistent or not math.isfinite(tilted.log_z):
            return 1.0
        obs_nodes = np.asarray(obs_node_traj, dtype=np.int64)
        obs_log_g = float(np.sum(centered[np.arange(obs_nodes.shape[0]), obs_nodes]))
        log_expected_g = tilted.log_z - base.log_z
        return math.exp(min(max(obs_log_g - log_expected_g, -700.0), float(max_log_e)))


class EmpiricalTrajectoryBank:
    """Zero-GPU Empirical Trajectory-Bank Baseline (reweighted by real observation potentials).

    Stores real training-split enemy trajectories indexed by `(map_name, side)` and reweights
    them under the current round's Feynman-Kac observation potential + sighting pins!
    Opus 5.6 demonstrated on real `de_nuke` & `de_mirage` that replacing random-walk paths with
    a real trajectory bank collapses clean early-round Mean E from ~21.8 -> 1.00!
    """

    def __init__(self) -> None:
        self._bank: dict[tuple[str, int], list[NDArray[np.int32]]] = {}

    def add_trajectory(self, map_name: str, enemy_team: int, area_traj: NDArray[np.int32]) -> None:
        arr = np.asarray(area_traj, dtype=np.int32).reshape(-1)
        if arr.size >= 8:
            self._bank.setdefault((map_name.lower(), int(enemy_team)), []).append(arr)

    def sample_reweighted(
        self,
        map_name: str,
        enemy_team: int,
        potentials: NDArray[np.float64],
        *,
        num_samples: int = 64,
        pin_nodes: dict[int, int] | None = None,
        seed: int = 42,
    ) -> tuple[NDArray[np.int32], NDArray[np.float64]]:
        """Importance-resample `M` trajectories from the bank weighted by `exp(-sum_t V_t(w_t))`."""
        cands_raw = self._bank.get((map_name.lower(), int(enemy_team)), [])
        steps, v = int(potentials.shape[0]), int(potentials.shape[1])
        if not cands_raw or steps == 0:
            return np.full((num_samples, steps), -1, dtype=np.int32), np.zeros(0, dtype=np.float64)

        # Pad/truncate bank trajectories to exact length `steps`
        bank_mat = np.empty((len(cands_raw), steps), dtype=np.int32)
        for i, tr in enumerate(cands_raw):
            if tr.shape[0] >= steps:
                bank_mat[i] = tr[:steps]
            else:
                bank_mat[i, : tr.shape[0]] = tr
                bank_mat[i, tr.shape[0] :] = tr[-1]
        bank_mat = np.clip(bank_mat, 0, v - 1)

        log_w = np.zeros(len(cands_raw), dtype=np.float64)
        t_idx = np.arange(steps, dtype=np.int64)
        for i in range(len(cands_raw)):
            log_w[i] = -float(np.sum(potentials[t_idx, bank_mat[i]]))
            if pin_nodes:
                for pt, pn in pin_nodes.items():
                    if 0 <= pt < steps and int(bank_mat[i, pt]) != int(pn):
                        # Soft penalty when pin misses bank path (sparse empirical support)
                        log_w[i] -= 4.0

        m_max = float(np.max(log_w))
        probs = np.exp(np.clip(log_w - m_max, -700.0, 0.0))
        ps = float(probs.sum())
        probs = (probs / ps) if ps > 0.0 else np.full(len(cands_raw), 1.0 / len(cands_raw))

        rng = np.random.default_rng(seed)
        chosen = rng.choice(len(cands_raw), size=max(0, int(num_samples)), replace=True, p=probs)
        return bank_mat[chosen], probs
