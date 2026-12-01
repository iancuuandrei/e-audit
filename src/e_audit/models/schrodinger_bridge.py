"""NavMesh Twisted Reflected Multi-Marginal Schrodinger Bridge (C++20 + OpenMP accelerated).

Solves exact log-domain Forward-Backward smoothing on a CS2 NavMesh graph with:
  - Automatic zero-flux Neumann wall boundaries (only walkable CSR edges exist),
  - Feynman-Kac visibility-killing & acoustic potentials V_t(x; O_{<=t}^team),
  - Multi-marginal sighting pins (spawn, confirmed visual sightings, death/kill ticks),
and draws M=64 exact exchangeable counterfactual hidden enemy trajectories per round!
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from e_audit.native.accel import csr_log_transition_step, sb_sample_round_native
from e_audit.physics.navmesh import NavGraph


def _logsumexp_1d(x: NDArray[np.float64]) -> float:
    m = float(np.max(x))
    if m <= -1e29:
        return -1e30
    return m + float(np.log(np.sum(np.exp(x - m))))


class NavMeshSchrodingerBridge:
    """Exact sparse log-domain Twisted Reflected Schrodinger Bridge on a CS2 NavGraph."""

    def __init__(
        self,
        graph: NavGraph,
        *,
        stay_prob: float = 0.35,
        step_scale_units: float = 180.0,
    ) -> None:
        self.graph = graph
        (
            self.fwd_log_w,
            self.bwd_indptr,
            self.bwd_indices,
            self.bwd_log_w,
        ) = graph.build_transitions(stay_prob=stay_prob, step_scale_units=step_scale_units)

    def forward_backward(
        self,
        potentials: NDArray[np.float64],
        *,
        pin_nodes: dict[int, int] | None = None,
        prior_log_prob: NDArray[np.float64] | None = None,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
        """Compute exact forward messages, backward messages, and smoothed marginals (T, V).

        Args:
            potentials: (T, V) Feynman-Kac potential V_t(x); positive kills mass, negative boosts.
            pin_nodes: Optional dict {step_t: node_idx} enforcing exact sightings (e.g. spawn/kill).
            prior_log_prob: Optional (V,) log-prior at t=0 (default uniform over walkable nodes).
        Returns:
            log_alpha: (T, V) forward filtered log-beliefs (normalized).
            log_beta: (T, V) backward smoothed log-potentials.
            log_gamma: (T, V) exact smoothed posterior log-marginals P(X_t = v | O_{1:T}, pins).
        """
        steps, v = potentials.shape
        pins = pin_nodes or {}
        neg_inf = -1e30

        log_alpha = np.full((steps, v), neg_inf, dtype=np.float64)
        log_beta = np.zeros((steps, v), dtype=np.float64)

        # t = 0 initialization
        if 0 in pins:
            log_alpha[0, int(pins[0])] = 0.0
        else:
            init = (
                prior_log_prob.copy()
                if prior_log_prob is not None
                else np.full(v, -np.log(float(v)), dtype=np.float64)
            )
            init = init - potentials[0]
            log_alpha[0] = init - _logsumexp_1d(init)

        # Forward pass (C++20 + OpenMP CSR log-transition)
        for t in range(1, steps):
            pred = csr_log_transition_step(
                self.graph.indptr,
                self.graph.indices,
                self.fwd_log_w,
                log_alpha[t - 1],
            )
            if t in pins:
                cur = np.full(v, neg_inf, dtype=np.float64)
                cur[int(pins[t])] = 0.0
                log_alpha[t] = cur
            else:
                cur = pred - potentials[t]
                z = _logsumexp_1d(cur)
                if z <= neg_inf * 0.5:
                    # Fallback to transition prior if potentials zeroed all support
                    z_p = _logsumexp_1d(pred)
                    log_alpha[t] = pred - z_p
                else:
                    log_alpha[t] = cur - z

        # Backward pass
        if (steps - 1) in pins:
            b_last = np.full(v, neg_inf, dtype=np.float64)
            b_last[int(pins[steps - 1])] = 0.0
            log_beta[steps - 1] = b_last

        for t in range(steps - 2, -1, -1):
            nxt = log_beta[t + 1] - potentials[t + 1]
            if (t + 1) in pins:
                pinned_nxt = np.full(v, neg_inf, dtype=np.float64)
                p_idx = int(pins[t + 1])
                pinned_nxt[p_idx] = log_beta[t + 1, p_idx]
                nxt = pinned_nxt
            b_t = csr_log_transition_step(
                self.bwd_indptr,
                self.bwd_indices,
                self.bwd_log_w,
                nxt,
            )
            b_max = float(np.max(b_t))
            log_beta[t] = b_t - b_max if b_max > neg_inf * 0.5 else np.zeros(v, dtype=np.float64)

        log_gamma = log_alpha + log_beta
        for t in range(steps):
            z = _logsumexp_1d(log_gamma[t])
            if z > neg_inf * 0.5:
                log_gamma[t] -= z
            else:
                log_gamma[t] = log_alpha[t]

        return log_alpha, log_beta, log_gamma

    def sample_counterfactual_trajectories(
        self,
        potentials: NDArray[np.float64],
        *,
        num_samples: int = 64,
        pin_nodes: dict[int, int] | None = None,
        prior_log_prob: NDArray[np.float64] | None = None,
        seed: int = 42,
    ) -> tuple[NDArray[np.int32], NDArray[np.float32], NDArray[np.float64]]:
        """Draw M exchangeable counterfactual trajectories via exact backward ancestral sampling.

        Returns:
            node_trajs: (M, T) NavMesh node indices.
            xyz_trajs: (M, T, 3) 3D Hammer-unit counterfactual enemy coordinates.
            log_gamma: (T, V) smoothed posterior log-marginals for forensic minimap rendering.
        """
        steps, v = potentials.shape
        pin_arr: NDArray[np.int32] | None = None
        if pin_nodes:
            pin_arr = np.full(steps, -1, dtype=np.int32)
            for t_k, n_k in pin_nodes.items():
                if 0 <= int(t_k) < steps:
                    pin_arr[int(t_k)] = int(n_k)

        native_res = sb_sample_round_native(
            self.graph.indptr,
            self.graph.indices,
            self.fwd_log_w,
            self.bwd_indptr,
            self.bwd_indices,
            self.bwd_log_w,
            potentials,
            pin_nodes_arr=pin_arr,
            prior_log_prob=prior_log_prob,
            num_samples=num_samples,
            seed=seed,
            return_log_gamma=True,
        )
        if native_res is not None:
            node_trajs, log_gamma_opt = native_res
            assert log_gamma_opt is not None
            return node_trajs, self.graph.coords[node_trajs], log_gamma_opt

        log_alpha, _log_beta, log_gamma = self.forward_backward(
            potentials, pin_nodes=pin_nodes, prior_log_prob=prior_log_prob
        )
        rng = np.random.default_rng(seed)
        node_trajs = np.empty((num_samples, steps), dtype=np.int32)

        # Sample terminal state x_{T-1} from smoothed posterior gamma_{T-1}
        p_last = np.exp(log_gamma[steps - 1] - _logsumexp_1d(log_gamma[steps - 1]))
        p_last /= np.sum(p_last)
        node_trajs[:, steps - 1] = rng.choice(v, size=num_samples, p=p_last).astype(np.int32)

        # Exact backward ancestral sampling grouped by unique next-node (fast vectorized!)
        for t in range(steps - 2, -1, -1):
            la_t = log_alpha[t]
            nxt_all = node_trajs[:, t + 1]
            unique_nxt, inv = np.unique(nxt_all, return_inverse=True)
            for u_idx, nxt_node_np in enumerate(unique_nxt):
                nxt_node = int(nxt_node_np)
                members = np.where(inv == u_idx)[0]
                s = int(self.graph.indptr[nxt_node])
                e = int(self.graph.indptr[nxt_node + 1])
                cand_j = self.graph.indices[s:e]
                log_p = la_t[cand_j] + self.fwd_log_w[s:e]
                z = _logsumexp_1d(log_p)
                if z <= -1e29:
                    node_trajs[members, t] = nxt_node
                else:
                    probs = np.exp(log_p - z)
                    probs /= float(np.sum(probs))
                    node_trajs[members, t] = rng.choice(
                        cand_j, size=members.shape[0], p=probs
                    ).astype(np.int32)

        xyz_trajs = self.graph.coords[node_trajs]  # (M, T, 3)
        return node_trajs, xyz_trajs, log_gamma
