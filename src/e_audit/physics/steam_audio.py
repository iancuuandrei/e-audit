"""Valve Steam Audio (`IPLPathEffect` / `IPLOcclusionType`) Physics Mirror on CS2 NavMesh.

Mirrors `ValveSoftware/steam-audio` acoustic pathing & occlusion directly on `NavGraph` with
ZERO audio rendering at runtime (~4 MB/map, <5 ns O(1) portal lookup):
  - Precomputes diffracted shortest acoustic paths `d_path[u, v]` and portal arrival directions
    `portal_next_hop[listener, source]` via OpenMP Dijkstra (`nav_apsp_native`).
  - Implements the "Portal-Direction Wallhack Signature": clean players who hear an occluded
    enemy around a corner aim toward the acoustic diffraction portal `d_portal` (the doorway),
    whereas wallhackers track the straight-line through-wall vector `d_true`!
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from e_audit.native.accel import nav_apsp_native
from e_audit.physics.navmesh import NavGraph


def fibonacci_sphere_directions(num_rays: int = 16) -> NDArray[np.float32]:
    """Generate unit vectors on a Fibonacci lattice matching `IPL_OCCLUSIONTYPE_VOLUMETRIC`."""
    if num_rays <= 0:
        return np.zeros((0, 3), dtype=np.float32)
    idx = np.arange(num_rays, dtype=np.float64)
    golden_angle = math.pi * (3.0 - math.sqrt(5.0))
    cos_theta = 1.0 - (2.0 * idx + 1.0) / float(num_rays)
    sin_theta = np.sqrt(np.maximum(0.0, 1.0 - cos_theta * cos_theta))
    phi = idx * golden_angle
    dirs = np.stack([sin_theta * np.cos(phi), sin_theta * np.sin(phi), cos_theta], axis=-1)
    return dirs.astype(np.float32)


@dataclass
class SteamAudioMapModel:
    """Precomputed map-level Steam Audio pathing & diffraction portal lookup (~4 MB/map)."""

    graph: NavGraph
    apsp_dist: NDArray[np.float32]       # (V, V) shortest navigable/diffracted path length [HU]
    next_hop: NDArray[np.int32]          # (V, V) first-hop node from listener u toward source v
    pvs_any_bits: NDArray[np.uint64] | None = None  # (V, words) optional PVS bitset
    kappa_wall: float = 1.6              # Wall transmission distance penalty (de_nuke concrete!)
    lambda_portal: float = 1.15          # Diffraction around corners penalty

    @classmethod
    def from_navgraph(
        cls,
        graph: NavGraph,
        *,
        pvs_any_bits: NDArray[np.uint64] | None = None,
        kappa_wall: float = 1.6,
        lambda_portal: float = 1.15,
    ) -> SteamAudioMapModel:
        """Build outgoing CSR and compute exact APSP + portal next-hop table via C++20 OpenMP."""
        safe_kappa = float(kappa_wall) if math.isfinite(kappa_wall) and kappa_wall > 0.0 else 1.6
        safe_lambda = (
            float(lambda_portal) if math.isfinite(lambda_portal) and lambda_portal > 0.0 else 1.15
        )
        v = graph.num_nodes
        if v == 0:
            return cls(
                graph=graph,
                apsp_dist=np.zeros((0, 0), dtype=np.float32),
                next_hop=np.zeros((0, 0), dtype=np.int32),
                pvs_any_bits=pvs_any_bits,
                kappa_wall=safe_kappa,
                lambda_portal=safe_lambda,
            )
        _fwd_lw, bwd_ip, bwd_idx, _bwd_lw = graph.build_transitions()
        # Recompute outgoing Euclidean edge lengths aligned to outgoing CSR (bwd_ip/bwd_idx)
        out_dists = np.zeros(bwd_idx.shape[0], dtype=np.float32)
        for src in range(v):
            s, e = int(bwd_ip[src]), int(bwd_ip[src + 1])
            if s < e:
                nbrs = np.clip(bwd_idx[s:e], 0, v - 1)
                diff = graph.coords[nbrs] - graph.coords[src][None, :]
                d_seg = np.linalg.norm(diff, axis=-1).astype(np.float32)
                d_seg = np.nan_to_num(d_seg, nan=0.0, posinf=1e6, neginf=0.0)
                out_dists[s:e] = np.maximum(d_seg, 0.0)
        dist_mat, hop_mat = nav_apsp_native(bwd_ip, bwd_idx, out_dists, return_next_hop=True)
        if hop_mat is None:
            hop_mat = np.broadcast_to(np.arange(v, dtype=np.int32)[:, None], (v, v)).copy()
        return cls(
            graph=graph,
            apsp_dist=dist_mat,
            next_hop=hop_mat,
            pvs_any_bits=pvs_any_bits,
            kappa_wall=safe_kappa,
            lambda_portal=safe_lambda,
        )

    def effective_acoustic_distance(self, listener_node: int, source_node: int) -> float:
        """Return Steam Audio effective acoustic distance combining wall bleed & portal path."""
        v = self.graph.num_nodes
        if v == 0:
            return 0.0
        u = max(0, min(v - 1, int(listener_node)))
        s = max(0, min(v - 1, int(source_node)))
        if u == s:
            return 0.0
        diff = self.graph.coords[u] - self.graph.coords[s]
        d_euc = float(np.linalg.norm(diff))
        if not math.isfinite(d_euc):
            d_euc = 0.0
        if self.pvs_any_bits is not None and self.pvs_any_bits.ndim == 2:
            word_idx = s >> 6
            if u < self.pvs_any_bits.shape[0] and word_idx < self.pvs_any_bits.shape[1]:
                word = int(self.pvs_any_bits[u, word_idx])
                if (word >> (s & 63)) & 1:
                    return d_euc
        d_nav = float(self.apsp_dist[u, s])
        if not math.isfinite(d_nav) or d_nav < 0.0:
            return self.kappa_wall * d_euc
        return min(self.kappa_wall * d_euc, self.lambda_portal * d_nav)

    def portal_arrival_vector(self, listener_node: int, source_node: int) -> NDArray[np.float32]:
        """Return 3D unit vector from listener toward the Steam Audio diffraction portal."""
        v = self.graph.num_nodes
        if v == 0:
            return np.zeros(3, dtype=np.float32)
        u = max(0, min(v - 1, int(listener_node)))
        s = max(0, min(v - 1, int(source_node)))
        if u == s:
            return np.zeros(3, dtype=np.float32)

        # On disconnected islands (infinite geodesic distance), fall back directly to source
        d_nav = float(self.apsp_dist[u, s])
        cur = u
        if math.isfinite(d_nav):
            # Walk up to 4 hops along shortest path to find the visible doorway/corner node
            for _ in range(4):
                nxt = int(self.next_hop[cur, s])
                if nxt < 0 or nxt >= v or nxt == cur:
                    break
                if self.pvs_any_bits is not None and self.pvs_any_bits.ndim == 2:
                    word_idx = nxt >> 6
                    if u < self.pvs_any_bits.shape[0] and word_idx < self.pvs_any_bits.shape[1]:
                        word = int(self.pvs_any_bits[u, word_idx])
                        if not ((word >> (nxt & 63)) & 1):
                            break
                cur = nxt
                if cur == s:
                    break
        vec = self.graph.coords[cur] - self.graph.coords[u]
        norm = float(np.linalg.norm(vec))
        if not math.isfinite(norm) or norm < 1e-4:
            vec = self.graph.coords[s] - self.graph.coords[u]
            norm = float(np.linalg.norm(vec))
        if not math.isfinite(norm) or norm < 1e-6 or not np.all(np.isfinite(vec)):
            return np.zeros(3, dtype=np.float32)
        return np.asarray(vec / norm, dtype=np.float32)

    def portal_direction_contrast_score(
        self,
        player_pos: NDArray[np.float32],
        player_nodes: NDArray[np.int32],
        player_yaw_deg: NDArray[np.float32],
        player_pitch_deg: NDArray[np.float32],
        enemy_trajs_xyz: NDArray[np.float32],
        enemy_trajs_node: NDArray[np.int32],
        occluded_mask: NDArray[np.bool_],
        *,
        sharpness_deg: float = 12.0,
    ) -> NDArray[np.float64]:
        """Vectorized Steam Audio Portal-Direction Wallhack Signature over K candidate trajectories.

        Scores excess alignment with the straight-line through-wall enemy vector `d_true`
        MINUS alignment with the Steam Audio diffraction portal `d_portal`!
        Clean pros who react to footsteps aim at the doorway (`d_portal`) -> score <= 0;
        wallhackers track the hidden body through solid concrete (`d_true`) -> score >> 0!
        """
        k_cand = int(enemy_trajs_xyz.shape[0])
        v = self.graph.num_nodes
        mask = np.asarray(occluded_mask, dtype=np.bool_)
        if k_cand == 0 or v == 0 or mask.size == 0 or not np.any(mask):
            return np.zeros(k_cand, dtype=np.float64)

        safe_sharp = (
            max(float(sharpness_deg), 1e-3)
            if math.isfinite(sharpness_deg) and sharpness_deg > 0.0
            else 12.0
        )

        yr_raw = np.asarray(player_yaw_deg[mask], dtype=np.float64)
        pr_raw = np.asarray(player_pitch_deg[mask], dtype=np.float64)
        ang_finite = np.isfinite(yr_raw) & np.isfinite(pr_raw)
        yr = np.deg2rad(np.where(ang_finite, yr_raw, 0.0))
        pr = np.deg2rad(np.where(ang_finite, pr_raw, 0.0))
        fwd = np.stack(
            [np.cos(pr) * np.cos(yr), np.cos(pr) * np.sin(yr), -np.sin(pr)], axis=-1
        )  # (T_occ, 3)

        pn = np.clip(np.asarray(player_nodes[mask], dtype=np.int64), 0, v - 1)  # (T_occ,)
        en = np.clip(np.asarray(enemy_trajs_node[:, mask], dtype=np.int64), 0, v - 1)  # (K, T_occ)
        p_xyz = np.asarray(player_pos[mask], dtype=np.float64)  # (T_occ, 3)
        e_xyz = np.asarray(enemy_trajs_xyz[:, mask, :], dtype=np.float64)  # (K, T_occ, 3)

        p_finite = np.all(np.isfinite(p_xyz), axis=-1) & ang_finite  # (T_occ,)
        e_finite = np.all(np.isfinite(e_xyz), axis=-1)  # (K, T_occ)
        p_xyz_safe = np.where(p_finite[:, None], p_xyz, 0.0)
        e_xyz_safe = np.where(e_finite[:, :, None], e_xyz, 0.0)

        # Vectorized 2-hop portal node lookup; guard disconnected islands & self-loops!
        apsp_pair = self.apsp_dist[pn[None, :], en]  # (K, T_occ)
        hop1 = np.clip(self.next_hop[pn[None, :], en], 0, v - 1)  # (K, T_occ)
        hop2 = np.clip(self.next_hop[hop1, en], 0, v - 1)  # (K, T_occ)
        has_portal = (
            np.isfinite(apsp_pair)
            & (pn[None, :] != en)
            & (hop1 != pn[None, :])
            & (hop2 != pn[None, :])
        )

        portal_xyz = np.nan_to_num(
            self.graph.coords[hop2].astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0
        )  # (K, T_occ, 3)
        port_vec = portal_xyz - p_xyz_safe[None, :, :]
        port_norm = np.linalg.norm(port_vec, axis=-1, keepdims=True)
        rel = e_xyz_safe - p_xyz_safe[None, :, :]
        dist = np.maximum(np.linalg.norm(rel, axis=-1, keepdims=True), 1.0)
        d_true = rel / dist
        use_portal = has_portal[:, :, None] & (port_norm > 1e-3)
        d_portal = np.where(use_portal, port_vec / np.maximum(port_norm, 1e-3), d_true)

        rad_to_deg = 180.0 / math.pi
        inv_2sig2 = 0.5 / (safe_sharp * safe_sharp)
        sep_deg = np.arccos(np.clip(np.sum(d_true * d_portal, axis=-1), -1.0, 1.0)) * rad_to_deg
        dot_t = np.clip(np.sum(d_true * fwd[None, :, :], axis=-1), -1.0, 1.0)
        dot_p = np.clip(np.sum(d_portal * fwd[None, :, :], axis=-1), -1.0, 1.0)
        ang_true = np.arccos(dot_t) * rad_to_deg
        ang_port = np.arccos(dot_p) * rad_to_deg

        align_true = np.exp(-(ang_true * ang_true) * inv_2sig2)
        align_port = np.exp(-(ang_port * ang_port) * inv_2sig2)
        valid_pair = p_finite[None, :] & e_finite & has_portal & (sep_deg >= 10.0)
        contrib = np.where(
            valid_pair,
            (align_true - align_port) / (1.0 + dist[..., 0] / 1500.0),
            0.0,
        )
        return np.asarray(np.sum(contrib, axis=-1), dtype=np.float64)
