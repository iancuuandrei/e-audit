"""[EXPERIMENTAL] Non-Reversible 5V Velocity-Lifted Kinetic CTMC with Guaranteed Poisson Tail.

Quarantined outside the default Path A pipeline. Fixes unbounded Poisson truncation mass loss
by computing the exact truncation order `P` guaranteeing tail mass `< tail_tol` (default `1e-9`).
"""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import NDArray

from e_audit.native.accel import kinetic_ctmc_step_native
from e_audit.physics.maps import MapContext


def min_poisson_order(
    rate: float,
    *,
    tail_tol: float = 1e-9,
    max_order: int | None = None,
) -> int:
    """Smallest truncation order P such that `1 - sum_{k=0}^P exp(-rate)*rate^k/k! <= tail_tol`.

    Scales `max_order` dynamically with `rate` and computes log-domain Poisson PMF terms so large
    rates (e.g. `rate = 100.0`) NEVER underflow `exp(-rate)` or silently truncate early!
    """
    if not math.isfinite(rate) or rate < 0.0:
        raise ValueError(f"rate must be finite and >= 0, got {rate}")
    if rate == 0.0:
        return 0
    cap = (
        int(max_order)
        if max_order is not None
        else max(64, int(math.ceil(rate + 12.0 * math.sqrt(rate) + 32.0)))
    )
    log_rate = math.log(rate)
    cdf = 0.0
    for k in range(0, cap + 1):
        log_p = -rate + float(k) * log_rate - math.lgamma(float(k + 1))
        if log_p > -745.0:
            cdf += math.exp(log_p)
        if 1.0 - cdf <= tail_tol:
            return k
    return cap


class KineticNavBridge5V:
    """Non-Reversible 5V Velocity-Lifted Kinetic CTMC with Exact Jensen Uniformization."""

    HEADING_VECS: NDArray[np.float64] = np.array(
        [[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0], [0.0, -1.0]], dtype=np.float64
    )

    def __init__(
        self,
        map_ctx: MapContext,
        *,
        speed_units_per_sec: float = 215.0,
        kappa_mom: float = 2.0,
        hold_switch_rate: float = 1.2,
    ) -> None:
        if map_ctx.num_nodes <= 0:
            raise ValueError(f"MapContext must have >= 1 node, got {map_ctx.num_nodes}")
        if not math.isfinite(speed_units_per_sec) or speed_units_per_sec < 0.0:
            raise ValueError(f"Invalid speed_units_per_sec: {speed_units_per_sec}")
        if not math.isfinite(kappa_mom):
            raise ValueError(f"Invalid kappa_mom: {kappa_mom}")
        if not math.isfinite(hold_switch_rate) or hold_switch_rate < 0.0:
            raise ValueError(f"Invalid hold_switch_rate: {hold_switch_rate}")

        self.map_ctx = map_ctx
        v = map_ctx.num_nodes
        self.n_states = 5 * v

        out_edges: list[list[tuple[int, float]]] = [[] for _ in range(self.n_states)]
        _, bwd_ip, bwd_idx, _ = map_ctx.get_transitions()

        max_exit = 0.0
        for u in range(v):
            s, e = int(bwd_ip[u]), int(bwd_ip[u + 1])
            nbrs = [int(bwd_idx[k]) for k in range(s, e) if int(bwd_idx[k]) != u]
            hold_s = 5 * u + 4
            for h in range(4):
                out_edges[hold_s].append((5 * u + h, hold_switch_rate * 0.25))
            max_exit = max(max_exit, hold_switch_rate)

            for h in range(4):
                src_s = 5 * u + h
                exit_rate = hold_switch_rate * 0.5
                out_edges[src_s].append((hold_s, hold_switch_rate * 0.5))
                if nbrs:
                    raw_scores: list[tuple[int, int, float, float]] = []
                    for nxt in nbrs:
                        dv = map_ctx.coords[nxt, :2] - map_ctx.coords[u, :2]
                        dist = max(float(np.linalg.norm(dv)), 24.0)
                        unit = dv.astype(np.float64) / dist
                        cos_a = float(np.dot(self.HEADING_VECS[h], unit))
                        h_nxt = int(np.argmax(self.HEADING_VECS @ unit))
                        raw_scores.append(
                            (nxt, h_nxt, dist, math.exp(max(-50.0, min(50.0, kappa_mom * cos_a))))
                        )
                    z_sc = sum(item[3] for item in raw_scores)
                    for nxt, h_nxt, dist, sc in raw_scores:
                        rate = (speed_units_per_sec / dist) * (sc / max(z_sc, 1e-12))
                        out_edges[src_s].append((5 * nxt + h_nxt, rate))
                        exit_rate += rate
                max_exit = max(max_exit, exit_rate)

        self.gamma = max(max_exit * 1.05, 1.0)
        incoming: list[list[tuple[int, float]]] = [[] for _ in range(self.n_states)]
        for src_s in range(self.n_states):
            sum_off = 0.0
            for dst_s, rate in out_edges[src_s]:
                p_val = rate / self.gamma
                incoming[dst_s].append((src_s, p_val))
                sum_off += p_val
            incoming[src_s].append((src_s, max(0.0, 1.0 - sum_off)))

        ip = [0]
        idx_l: list[int] = []
        w_l: list[float] = []
        for dst_s in range(self.n_states):
            for src_s, pw in incoming[dst_s]:
                idx_l.append(src_s)
                w_l.append(pw)
            ip.append(len(idx_l))
        self.indptr = np.asarray(ip, dtype=np.int32)
        self.indices = np.asarray(idx_l, dtype=np.int32)
        self.p_weights = np.asarray(w_l, dtype=np.float64)

    def propagate_step(
        self,
        state_5v: NDArray[np.float64],
        *,
        dt_sec: float = 0.25,
        tail_tol: float = 1e-9,
    ) -> NDArray[np.float64]:
        """Advance lifted 5V distribution with exact guaranteed Poisson tail bound <= `tail_tol`."""
        if not math.isfinite(dt_sec) or dt_sec < 0.0:
            raise ValueError(f"dt_sec must be finite and >= 0, got {dt_sec}")
        st = np.asarray(state_5v, dtype=np.float64)
        if st.shape != (self.n_states,):
            raise ValueError(f"Expected state_5v shape ({self.n_states},), got {st.shape}")
        cur = np.maximum(np.nan_to_num(st, nan=0.0, posinf=0.0, neginf=0.0), 0.0)
        if dt_sec == 0.0:
            return cur.copy()

        gamma_dt = self.gamma * dt_sec
        n_sub = max(1, int(math.ceil(gamma_dt / 2.0)))
        sub_rate = gamma_dt / float(n_sub)
        eff_order = min_poisson_order(sub_rate, tail_tol=tail_tol / float(n_sub))
        for _ in range(n_sub):
            cur = kinetic_ctmc_step_native(
                self.indptr,
                self.indices,
                self.p_weights,
                cur,
                gamma_dt=sub_rate,
                order_p=eff_order,
            )
            cur = np.maximum(np.nan_to_num(cur, nan=0.0, posinf=0.0, neginf=0.0), 0.0)
        return cur

    def marginal_over_nodes(self, state_5v: NDArray[np.float64]) -> NDArray[np.float64]:
        st = np.asarray(state_5v, dtype=np.float64)
        if st.shape != (self.n_states,):
            raise ValueError(f"Expected state_5v shape ({self.n_states},), got {st.shape}")
        clean = np.nan_to_num(st, nan=0.0, posinf=0.0, neginf=0.0)
        return np.asarray(clean.reshape(self.map_ctx.num_nodes, 5).sum(axis=1), dtype=np.float64)
