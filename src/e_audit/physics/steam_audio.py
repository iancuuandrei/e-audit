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
        _fwd_lw, bwd_ip, bwd_idx, _bwd_lw = graph.build_transitions()
        # Recompute outgoing Euclidean edge lengths aligned to outgoing CSR (bwd_ip/bwd_idx)
        out_dists = np.empty(bwd_idx.shape[0], dtype=np.float32)
        for src in range(graph.num_nodes):
            s, e = int(bwd_ip[src]), int(bwd_ip[src + 1])
            if s < e:
                diff = graph.coords[bwd_idx[s:e]] - graph.coords[src][None, :]
                out_dists[s:e] = np.linalg.norm(diff, axis=-1).astype(np.float32)
        dist_mat, hop_mat = nav_apsp_native(bwd_ip, bwd_idx, out_dists, return_next_hop=True)
        assert hop_mat is not None
        return cls(
            graph=graph,
            apsp_dist=dist_mat,
            next_hop=hop_mat,
            pvs_any_bits=pvs_any_bits,
            kappa_wall=kappa_wall,
            lambda_portal=lambda_portal,
        )

    def effective_acoustic_distance(self, listener_node: int, source_node: int) -> float:
        """Return Steam Audio effective acoustic distance combining wall bleed & portal path."""
        diff = self.graph.coords[listener_node] - self.graph.coords[source_node]
        d_euc = float(np.linalg.norm(diff))
        if self.pvs_any_bits is not None:
            words = self.pvs_any_bits.shape[1]
            word = int(self.pvs_any_bits[listener_node, source_node >> 6]) if words > 0 else 0
            if (word >> (source_node & 63)) & 1:
                return d_euc
        d_nav = float(self.apsp_dist[listener_node, source_node])
        if not math.isfinite(d_nav):
            return self.kappa_wall * d_euc
        return min(self.kappa_wall * d_euc, self.lambda_portal * d_nav)

    def portal_arrival_vector(self, listener_node: int, source_node: int) -> NDArray[np.float32]:
        """Return 3D unit vector from listener toward the Steam Audio diffraction portal."""
        cur = listener_node
        # Walk up to 4 hops along shortest path to find the visible doorway/corner node
        for _ in range(4):
            nxt = int(self.next_hop[cur, source_node])
            if nxt == cur:
                break
            if self.pvs_any_bits is not None:
                word = int(self.pvs_any_bits[listener_node, nxt >> 6])
                if not ((word >> (nxt & 63)) & 1):
                    break
            cur = nxt
            if cur == source_node:
                break
        vec = self.graph.coords[cur] - self.graph.coords[listener_node]
        norm = float(np.linalg.norm(vec))
        if norm < 1e-4:
            vec = self.graph.coords[source_node] - self.graph.coords[listener_node]
            norm = max(float(np.linalg.norm(vec)), 1e-4)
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
        k_cand = enemy_trajs_xyz.shape[0]
        mask = np.asarray(occluded_mask, dtype=np.bool_)
        if not np.any(mask):
            return np.zeros(k_cand, dtype=np.float64)

        yr = np.deg2rad(player_yaw_deg[mask]).astype(np.float64)
        pr = np.deg2rad(player_pitch_deg[mask]).astype(np.float64)
        fwd = np.stack(
            [np.cos(pr) * np.cos(yr), np.cos(pr) * np.sin(yr), -np.sin(pr)], axis=-1
        )  # (T_occ, 3)

        pn = player_nodes[mask]                     # (T_occ,)
        en = enemy_trajs_node[:, mask]              # (K, T_occ)
        p_xyz = player_pos[mask].astype(np.float64) # (T_occ, 3)
        e_xyz = enemy_trajs_xyz[:, mask, :].astype(np.float64)  # (K, T_occ, 3)

        # Vectorized 2-hop portal node lookup: first hop(s) along geodesic path toward enemy
        hop1 = self.next_hop[pn[None, :], en]       # (K, T_occ)
        hop2 = self.next_hop[hop1, en]              # (K, T_occ)
        portal_xyz = self.graph.coords[hop2].astype(np.float64)  # (K, T_occ, 3)
        port_vec = portal_xyz - p_xyz[None, :, :]
        port_norm = np.linalg.norm(port_vec, axis=-1, keepdims=True)
        rel = e_xyz - p_xyz[None, :, :]
        dist = np.maximum(np.linalg.norm(rel, axis=-1, keepdims=True), 1.0)
        d_true = rel / dist
        d_portal = np.where(port_norm > 1e-3, port_vec / np.maximum(port_norm, 1e-3), d_true)

        rad_to_deg = 180.0 / math.pi
        inv_2sig2 = 0.5 / (sharpness_deg * sharpness_deg)
        sep_deg = np.arccos(np.clip(np.sum(d_true * d_portal, axis=-1), -1.0, 1.0)) * rad_to_deg
        dot_t = np.clip(np.sum(d_true * fwd[None, :, :], axis=-1), -1.0, 1.0)
        dot_p = np.clip(np.sum(d_portal * fwd[None, :, :], axis=-1), -1.0, 1.0)
        ang_true = np.arccos(dot_t) * rad_to_deg
        ang_port = np.arccos(dot_p) * rad_to_deg

        align_true = np.exp(-(ang_true * ang_true) * inv_2sig2)
        align_port = np.exp(-(ang_port * ang_port) * inv_2sig2)
        contrib = np.where(
            sep_deg >= 10.0,
            (align_true - align_port) / (1.0 + dist[..., 0] / 1500.0),
            0.0,
        )
        return np.asarray(np.sum(contrib, axis=-1), dtype=np.float64)
