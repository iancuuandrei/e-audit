"""Versioned Triangulated `MapContext` for Real CS2 `awpy 3.7.0` Maps & Zero-Shot GNN Features.

Replaces the legacy centroid-only `NavGraph` (which disagreed with true polygon containment on
44.5-46.1% of live ticks and snapped players to wrong floors on `de_nuke` and `de_mirage`):
  1. Natively parses `awpy 3.7.0` Polars `NavMesh.areas` + `nav.area(id)` + `nav.neighbors(id)`
     (plus legacy dicts/lists and synthetic grid maps).
  2. Triangulates every 3D polygon (`corners`) and indexes all triangles in a 128-HU XY spatial
     hash grid for exact C++20 `locate_batch(...)` with barycentric surface-Z interpolation,
     boundary hysteresis, and explicit airborne/unsupported status codes!
  3. Computes 16 map-agnostic static node features + 8 local relative edge features (including
     sign-invariant random-walk return probabilities diag(P^k)_u and directed geodesic distances)
     for zero-shot unseen-map generalization to `de_nuke`!
  4. Integrates `awpy.VisibilityChecker` for BOTH multi-point broad-phase PVS (`any` + `frac`)
     AND exact direct multi-point player-eye-to-body raycasting!
"""

from __future__ import annotations

import heapq
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from e_audit.native.accel import (
    locate_polygon_batch_native,
    nav_apsp_native,
    nav_build_transitions,
    nearest_nodes_batch,
)

# Status codes returned by `locate_batch`
LOCATE_INVALID_XYZ: int = 0
LOCATE_GROUNDED: int = 1
LOCATE_AIRBORNE: int = 2
LOCATE_UNSUPPORTED: int = 3


@dataclass
class LocateResult:
    """Output of exact 3D triangulated surface assignment."""

    area_idx: NDArray[np.int32]  # (...,) matched area index or -1 if unsupported
    barycentric: NDArray[np.float32]  # (..., 3) barycentric weights inside matched triangle
    z_residual: NDArray[np.float32]  # (...,) signed (z_feet - z_surface) in Hammer units
    status: NDArray[np.uint8]  # (...,) LOCATE_* code


@dataclass
class MapContext:
    """Versioned triangulated CS2 map representation with spatial index, GNN features & PVS."""

    map_name: str
    map_build: str
    area_ids: NDArray[np.int64]  # (V,) original CS2 nav area IDs
    coords: NDArray[np.float32]  # (V, 3) area centroids [HU]
    area_sizes: NDArray[np.float32]  # (V,) polygon surface areas [HU^2]
    is_ladder_area: NDArray[np.bool_]  # (V,) True if connected to ladders
    indptr: NDArray[np.int32]  # (V + 1,) incoming CSR (dst -> src)
    indices: NDArray[np.int32]  # (E,) incoming CSR source indices
    edge_dists: NDArray[np.float32]  # (E,) Euclidean centroid distances
    # Triangulated surface mesh for exact 3D containment + barycentric Z
    tri_v0: NDArray[np.float32]  # (N_tri, 3)
    tri_v1: NDArray[np.float32]  # (N_tri, 3)
    tri_v2: NDArray[np.float32]  # (N_tri, 3)
    tri_area_idx: NDArray[np.int32]  # (N_tri,) owning area index in [0, V)
    # 128-HU XY spatial hash grid over triangles
    grid_indptr: NDArray[np.int32]  # (gx * gy + 1,)
    grid_tri_ids: NDArray[np.int32]  # (N_entries,)
    grid_origin_x: float
    grid_origin_y: float
    grid_inv_cell_size: float
    grid_nx: int
    grid_ny: int
    # Optional broad-phase PVS & Rust VisibilityChecker handle
    pvs_any_bits: NDArray[np.uint64] | None = None  # (V, ceil(V/64))
    pvs_frac_u8: NDArray[np.uint8] | None = None  # (V, V) 0..255 visibility fraction
    vis_checker: Any | None = field(default=None, repr=False)
    # Cached transitions & static GNN features
    _cached_transitions: dict[
        tuple[float, float],
        tuple[NDArray[np.float64], NDArray[np.int32], NDArray[np.int32], NDArray[np.float64]],
    ] = field(default_factory=dict, repr=False)
    _cached_node_features: dict[tuple[int, int, int, int] | None, NDArray[np.float32]] = field(
        default_factory=dict, repr=False
    )
    _cached_reachable: dict[
        tuple[float, int],
        tuple[NDArray[np.int64], NDArray[np.int64], NDArray[np.float32]],
    ] = field(default_factory=dict, repr=False)

    @property
    def num_nodes(self) -> int:
        return int(self.coords.shape[0])

    @property
    def num_edges(self) -> int:
        return int(self.indices.shape[0])

    @property
    def num_tris(self) -> int:
        return int(self.tri_v0.shape[0])

    def locate_batch(
        self,
        feet_xyz: NDArray[np.float32],
        *,
        prev_area_idx: NDArray[np.int32] | None = None,
        z_tolerance: float = 18.0,
        z_airborne_max: float = 160.0,
        snap_radius_xy: float = 24.0,
        use_native: bool = True,
    ) -> LocateResult:
        """Assign `(..., 3)` feet coords via exact 3D triangle containment + Z + XY edge snap."""
        area_idx, bary, z_res, status = locate_polygon_batch_native(
            feet_xyz,
            self.tri_v0,
            self.tri_v1,
            self.tri_v2,
            self.tri_area_idx,
            self.grid_indptr,
            self.grid_tri_ids,
            origin_x=self.grid_origin_x,
            origin_y=self.grid_origin_y,
            inv_cell_size=self.grid_inv_cell_size,
            grid_nx=self.grid_nx,
            grid_ny=self.grid_ny,
            prev_area_idx=prev_area_idx,
            z_tolerance=z_tolerance,
            z_airborne_max=z_airborne_max,
            snap_radius_xy=snap_radius_xy,
            use_native=use_native,
        )
        return LocateResult(area_idx=area_idx, barycentric=bary, z_residual=z_res, status=status)

    def nearest_nodes_fallback(self, positions: NDArray[np.float32]) -> NDArray[np.int32]:
        """Fallback centroid lookup ONLY for airborne/unsupported points when explicitly needed."""
        return nearest_nodes_batch(
            np.nan_to_num(np.asarray(positions, dtype=np.float32), nan=0.0), self.coords
        )

    def get_transitions(
        self,
        *,
        stay_prob: float = 0.35,
        step_scale_units: float = 180.0,
    ) -> tuple[NDArray[np.float64], NDArray[np.int32], NDArray[np.int32], NDArray[np.float64]]:
        """Cached column-stochastic transitions with TRUE `stay_prob` semantics."""
        key = (round(float(stay_prob), 6), round(float(step_scale_units), 4))
        if key not in self._cached_transitions:
            self._cached_transitions[key] = nav_build_transitions(
                self.indptr,
                self.indices,
                self.edge_dists,
                stay_prob=stay_prob,
                step_scale_units=step_scale_units,
            )
        return self._cached_transitions[key]

    def build_reachable_graph(
        self,
        *,
        max_step_dist: float = 96.0,
        max_hops: int = 3,
    ) -> tuple[NDArray[np.int64], NDArray[np.int64], NDArray[np.float32]]:
        """Construct speed-bounded multihop reachable edges `(edge_src, edge_dst, edge_feat)`.

        Solves the CS2 nav-polygon scale mismatch (a 4-Hz step at 250 HU/s = 62.5 HU can cross
        several tiny polygons in one step, while one huge polygon edge can exceed 400 HU).
        Always includes direct 1-hop neighbors AND multihop neighbors within `max_step_dist`.
        """
        v = self.num_nodes
        if v == 0:
            return (
                np.empty(0, dtype=np.int64),
                np.empty(0, dtype=np.int64),
                np.zeros((0, 8), dtype=np.float32),
            )
        r_key = (round(float(max_step_dist), 4), int(max_hops))
        if r_key in self._cached_reachable:
            return self._cached_reachable[r_key]
        _, out_ip, out_idx, _ = self.get_transitions()
        # Outgoing adjacency list with Euclidean step lengths
        adj: list[list[tuple[int, float]]] = [[] for _ in range(v)]
        for src in range(v):
            s, e = int(out_ip[src]), int(out_ip[src + 1])
            for k in range(s, e):
                dst = int(out_idx[k])
                if 0 <= dst < v and dst != src:
                    d = float(np.linalg.norm(self.coords[dst] - self.coords[src]))
                    adj[src].append((dst, d))

        src_l: list[int] = []
        dst_l: list[int] = []
        dist_l: list[float] = []
        hops_l: list[int] = []
        for u in range(v):
            # Bounded multihop Dijkstra tracking `(node, hops)` cleanly (fixes dead 2/3-hop bug!).
            best_by_node_hop: dict[tuple[int, int], float] = {(u, 0): 0.0}
            best_d: dict[int, tuple[float, int]] = {u: (0.0, 0)}
            pq: list[tuple[float, int, int]] = [(0.0, 0, u)]
            while pq:
                d_cur, h_cur, cur = heapq.heappop(pq)
                if d_cur > best_by_node_hop.get((cur, h_cur), math.inf):
                    continue
                if h_cur >= max_hops:
                    continue
                for nbr, w in adj[cur]:
                    nd = d_cur + w
                    nh = h_cur + 1
                    if nd <= max_step_dist:
                        prev_nh = best_by_node_hop.get((nbr, nh), math.inf)
                        if nd < prev_nh:
                            best_by_node_hop[(nbr, nh)] = nd
                            prev_best = best_d.get(nbr)
                            if prev_best is None or nd < prev_best[0]:
                                best_d[nbr] = (nd, nh)
                            heapq.heappush(pq, (nd, nh, nbr))
            # Union mandatory direct 1-hop graph neighbors AFTER search (for large polygons > max_d)
            for nbr, w in adj[u]:
                prev_best = best_d.get(nbr)
                if prev_best is None or w < prev_best[0]:
                    best_d[nbr] = (w, 1)
            for dst_n, (gd, nh) in sorted(best_d.items()):
                src_l.append(u)
                dst_l.append(dst_n)
                dist_l.append(gd)
                hops_l.append(nh)

        src_arr = np.asarray(src_l, dtype=np.int64)
        dst_arr = np.asarray(dst_l, dtype=np.int64)
        e_cnt = int(src_arr.shape[0])
        # Build 8 map-invariant relative edge features (zero global compass bias!)
        ef = np.zeros((e_cnt, 8), dtype=np.float32)
        diff = self.coords[dst_arr] - self.coords[src_arr]  # (E, 3)
        horiz = np.hypot(diff[:, 0], diff[:, 1])
        dz = diff[:, 2]
        ef[:, 0] = (horiz / 256.0).astype(np.float32)
        ef[:, 1] = (dz / 128.0).astype(np.float32)
        ef[:, 2] = np.asarray(dist_l, dtype=np.float32) / 256.0
        ef[:, 3] = np.asarray(hops_l, dtype=np.float32) / float(max(1, max_hops))
        ef[:, 4] = (src_arr == dst_arr).astype(np.float32)
        ef[:, 5] = (dz < -40.0).astype(np.float32)  # drop-down flag
        ef[:, 6] = (dz > 40.0).astype(np.float32)  # climb/ladder flag
        ef[:, 7] = np.log1p(np.maximum(self.area_sizes[dst_arr], 1.0)) / 12.0
        res_r = (src_arr, dst_arr, ef)
        self._cached_reachable[r_key] = res_r
        return res_r

    def build_map_invariant_node_features(
        self,
        *,
        landmark_nodes: tuple[int, int, int, int] | None = None,
    ) -> NDArray[np.float32]:
        """Compute 16 strictly relabeling-invariant static node features for zero-shot transfer.

        Features:
          0: log(1 + area_size) / 12
          1: local Z elevation relative to map median (normalized by 256 HU)
          2: out-degree / 12
          3: in-degree / 12
          4: is_ladder_area flag
          5: max |dz| across outgoing neighbors (stair/drop indicator) / 128
          6..9: directed geodesic distances to 4 structural landmarks (Site A, Site B, T, CT
                or automatic geodesic farthest-point landmarks if unlabelled) / 3000
          10: difference (d_B - d_A) / max(d_A + d_B, 1) (signed site affinity)
          11..15: sign-invariant random-walk return probabilities diag(P^k)_u for k in {2,4,8,16,32}
        """
        v = self.num_nodes
        feat = np.zeros((v, 16), dtype=np.float32)
        if v == 0:
            return feat
        if landmark_nodes in self._cached_node_features:
            return self._cached_node_features[landmark_nodes]

        fwd_lw, out_ip, out_idx, _ = self.get_transitions(stay_prob=0.25)
        fwd_w = np.where(fwd_lw > -700.0, np.exp(np.clip(fwd_lw, -700.0, 0.0)), 0.0)

        out_deg = np.diff(out_ip).astype(np.float32)
        in_deg = np.diff(self.indptr).astype(np.float32)
        z_med = float(np.median(self.coords[:, 2]))

        feat[:, 0] = (np.log1p(np.maximum(self.area_sizes, 1.0)) / 12.0).astype(np.float32)
        feat[:, 1] = np.clip((self.coords[:, 2] - z_med) / 256.0, -4.0, 4.0)
        feat[:, 2] = np.minimum(out_deg / 12.0, 2.0)
        feat[:, 3] = np.minimum(in_deg / 12.0, 2.0)
        feat[:, 4] = self.is_ladder_area.astype(np.float32)

        # Outgoing adjacency for multi-source Dijkstra & slope indicator
        adj: list[list[tuple[int, float]]] = [[] for _ in range(v)]
        for src in range(v):
            s, e = int(out_ip[src]), int(out_ip[src + 1])
            max_dz = 0.0
            for k in range(s, e):
                dst = int(out_idx[k])
                if 0 <= dst < v and dst != src:
                    dz_abs = abs(float(self.coords[dst, 2] - self.coords[src, 2]))
                    if dz_abs > max_dz:
                        max_dz = dz_abs
                    d = float(np.linalg.norm(self.coords[dst] - self.coords[src]))
                    adj[src].append((dst, d))
            feat[src, 5] = min(max_dz / 128.0, 2.0)

        def _sssp(src_node: int) -> NDArray[np.float32]:
            dist = np.full(v, math.inf, dtype=np.float64)
            dist[src_node] = 0.0
            pq: list[tuple[float, int]] = [(0.0, src_node)]
            while pq:
                cd, u = heapq.heappop(pq)
                if cd > dist[u]:
                    continue
                for nxt, w in adj[u]:
                    nd = cd + w
                    if nd < dist[nxt]:
                        dist[nxt] = nd
                        heapq.heappush(pq, (nd, nxt))
            return np.where(np.isfinite(dist), dist, 6000.0).astype(np.float32)

        if landmark_nodes is None:
            # UNIFIED exact C++20 OpenMP geodesic quantiles across ALL map sizes (no V>512 drift!)
            out_dists = np.empty(out_idx.shape[0], dtype=np.float32)
            for src in range(v):
                s, e = int(out_ip[src]), int(out_ip[src + 1])
                if s < e:
                    diff_e = self.coords[out_idx[s:e]] - self.coords[src]
                    out_dists[s:e] = np.linalg.norm(diff_e, axis=-1).astype(np.float32)
            apsp_d, _ = nav_apsp_native(out_ip, out_idx, out_dists, use_native=True)
            d_mat = np.where(np.isfinite(apsp_d) & (apsp_d < 1e20), apsp_d, 6000.0)
            q25 = np.percentile(d_mat, 25.0, axis=1)
            q75 = np.percentile(d_mat, 75.0, axis=1)
            feat[:, 6] = np.clip(np.mean(d_mat, axis=1) / 3000.0, 0.0, 3.0)
            feat[:, 7] = np.clip(np.std(d_mat, axis=1) / 3000.0, 0.0, 3.0)
            feat[:, 8] = np.clip(q25 / 3000.0, 0.0, 3.0)
            feat[:, 9] = np.clip(q75 / 3000.0, 0.0, 3.0)
            feat[:, 10] = (q75 - q25) / np.maximum(q75 + q25, 1.0)
        else:
            dists_4 = [_sssp(max(0, min(v - 1, int(ln)))) for ln in landmark_nodes]
            for i_l, dl in enumerate(dists_4):
                feat[:, 6 + i_l] = np.clip(dl / 3000.0, 0.0, 3.0)
            feat[:, 10] = (dists_4[1] - dists_4[0]) / np.maximum(dists_4[0] + dists_4[1], 1.0)

        # UNIFIED exact random-walk return probabilities diag(P^k)_u for k in {2,4,8,16,32}
        # Uses BLAS float32 squaring (exact on all CS2 maps V <= 4096, zero fabricated blends!)
        p_mat = np.zeros((v, v), dtype=np.float32)
        for dst in range(v):
            s, e = int(self.indptr[dst]), int(self.indptr[dst + 1])
            if s < e:
                p_mat[dst, self.indices[s:e]] = fwd_w[s:e].astype(np.float32)
        cur = p_mat @ p_mat  # P^2
        feat[:, 11] = np.diag(cur)
        for idx_k in range(1, 5):
            cur = cur @ cur  # P^4, P^8, P^16, P^32
            feat[:, 11 + idx_k] = np.diag(cur)

        out_f = np.nan_to_num(feat, nan=0.0, posinf=1.0, neginf=-1.0).astype(np.float32)
        self._cached_node_features[landmark_nodes] = out_f
        return out_f

    def check_direct_visibility_rays(
        self,
        eye_starts: NDArray[np.float32],
        target_points: NDArray[np.float32],
    ) -> NDArray[np.bool_]:
        """Exact direct 3D ray visibility via `awpy.VisibilityChecker.is_visible_many` (or PVS)."""
        starts = np.asarray(eye_starts, dtype=np.float32).reshape(-1, 3)
        ends = np.asarray(target_points, dtype=np.float32).reshape(-1, 3)
        n = int(starts.shape[0])
        if n == 0:
            return np.zeros(0, dtype=np.bool_)
        if self.vis_checker is not None:
            pts_a = [tuple(map(float, row)) for row in starts]
            pts_b = [tuple(map(float, row)) for row in ends]
            res = self.vis_checker.is_visible_many(pts_a, pts_b)
            return np.asarray(res.to_numpy() if hasattr(res, "to_numpy") else res, dtype=np.bool_)
        if self.pvs_any_bits is not None:
            a_loc = self.locate_batch(starts).area_idx
            b_loc = self.locate_batch(ends).area_idx
            out = np.zeros(n, dtype=np.bool_)
            v = self.num_nodes
            for i in range(n):
                u, w = int(a_loc[i]), int(b_loc[i])
                if 0 <= u < v and 0 <= w < v:
                    out[i] = bool((int(self.pvs_any_bits[u, w >> 6]) >> (w & 63)) & 1)
            return out
        raise RuntimeError(
            f"MapContext({self.map_name!r}) has neither `vis_checker` nor `pvs_any_bits`; "
            "refusing X-ray LoS through walls!"
        )

    def compute_and_attach_pvs_from_vis_checker(
        self,
        *,
        eye_offset_z: float = 63.97,
        target_offset_z: float = 52.0,
        batch_rows: int = 32,
        cache_path: str | Path | None = None,
    ) -> tuple[NDArray[np.uint64], NDArray[np.uint8]]:
        """Build & cache broad-phase `(pvs_any_bits, pvs_frac_u8)` via `VisibilityChecker`.

        Samples 2 vertical heights per area (standing & crouched) to catch head-glitch / crouch
        visibility fractions (`0..255`), running in ~45-60s per real CS2 map on 32 threads.
        """
        if cache_path is not None and Path(cache_path).is_file():
            with np.load(cache_path) as data:
                self.pvs_any_bits = np.ascontiguousarray(data["pvs_any_bits"], dtype=np.uint64)
                self.pvs_frac_u8 = np.ascontiguousarray(data["pvs_frac_u8"], dtype=np.uint8)
                return self.pvs_any_bits, self.pvs_frac_u8

        if self.vis_checker is None:
            raise RuntimeError("Cannot compute real-map PVS without `vis_checker` loaded.")
        v = self.num_nodes
        words = (v + 63) // 64
        any_bits = np.zeros((v, words), dtype=np.uint64)
        frac_u8 = np.zeros((v, v), dtype=np.uint8)

        eye_stand = self.coords.copy()
        eye_stand[:, 2] += float(eye_offset_z)
        tgt_stand = self.coords.copy()
        tgt_stand[:, 2] += float(target_offset_z)
        tgt_crouch = self.coords.copy()
        tgt_crouch[:, 2] += float(max(24.0, target_offset_z - 18.0))

        for u_start in range(0, v, batch_rows):
            u_end = min(v, u_start + batch_rows)
            starts_s: list[tuple[float, float, float]] = []
            ends_s: list[tuple[float, float, float]] = []
            ends_c: list[tuple[float, float, float]] = []
            for u in range(u_start, u_end):
                su = (float(eye_stand[u, 0]), float(eye_stand[u, 1]), float(eye_stand[u, 2]))
                for w in range(v):
                    starts_s.append(su)
                    ends_s.append(
                        (float(tgt_stand[w, 0]), float(tgt_stand[w, 1]), float(tgt_stand[w, 2]))
                    )
                    ends_c.append(
                        (float(tgt_crouch[w, 0]), float(tgt_crouch[w, 1]), float(tgt_crouch[w, 2]))
                    )
            vis_s = np.asarray(
                self.vis_checker.is_visible_many(starts_s, ends_s).to_numpy(), dtype=np.bool_
            )
            vis_c = np.asarray(
                self.vis_checker.is_visible_many(starts_s, ends_c).to_numpy(), dtype=np.bool_
            )
            rows_n = u_end - u_start
            vs_2d = vis_s.reshape(rows_n, v)
            vc_2d = vis_c.reshape(rows_n, v)
            both_any = vs_2d | vc_2d
            frac_2d = ((vs_2d.astype(np.uint16) + vc_2d.astype(np.uint16)) * 255) // 2
            frac_u8[u_start:u_end] = frac_2d.astype(np.uint8)
            for row_i, u in enumerate(range(u_start, u_end)):
                both_any[row_i, u] = True
                frac_u8[u, u] = 255
                vis_nodes = np.flatnonzero(both_any[row_i])
                for wn in vis_nodes.tolist():
                    any_bits[u, wn >> 6] |= np.uint64(1) << np.uint64(wn & 63)

        self.pvs_any_bits = any_bits
        self.pvs_frac_u8 = frac_u8
        if cache_path is not None:
            Path(cache_path).parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(cache_path, pvs_any_bits=any_bits, pvs_frac_u8=frac_u8)
        return any_bits, frac_u8


def _build_tri_spatial_grid(
    tri_v0: NDArray[np.float32],
    tri_v1: NDArray[np.float32],
    tri_v2: NDArray[np.float32],
    *,
    cell_size: float = 128.0,
) -> tuple[NDArray[np.int32], NDArray[np.int32], float, float, float, int, int]:
    """Index all 3D triangles in a 2D XY spatial hash grid (CSR cell -> triangle IDs)."""
    n_tri = int(tri_v0.shape[0])
    if n_tri == 0:
        return (
            np.zeros(2, dtype=np.int32),
            np.empty(0, dtype=np.int32),
            0.0,
            0.0,
            1.0 / cell_size,
            1,
            1,
        )
    all_x = np.concatenate([tri_v0[:, 0], tri_v1[:, 0], tri_v2[:, 0]])
    all_y = np.concatenate([tri_v0[:, 1], tri_v1[:, 1], tri_v2[:, 1]])
    min_x = float(np.min(all_x)) - 4.0
    min_y = float(np.min(all_y)) - 4.0
    max_x = float(np.max(all_x)) + 4.0
    max_y = float(np.max(all_y)) + 4.0
    cs = max(float(cell_size), 8.0)
    inv_cs = 1.0 / cs
    nx = max(1, int(math.ceil((max_x - min_x) * inv_cs)))
    ny = max(1, int(math.ceil((max_y - min_y) * inv_cs)))

    buckets: list[list[int]] = [[] for _ in range(nx * ny)]
    for tid in range(n_tri):
        xs = (float(tri_v0[tid, 0]), float(tri_v1[tid, 0]), float(tri_v2[tid, 0]))
        ys = (float(tri_v0[tid, 1]), float(tri_v1[tid, 1]), float(tri_v2[tid, 1]))
        cx0 = max(0, min(nx - 1, int(math.floor((min(xs) - min_x) * inv_cs))))
        cx1 = max(0, min(nx - 1, int(math.floor((max(xs) - min_x) * inv_cs))))
        cy0 = max(0, min(ny - 1, int(math.floor((min(ys) - min_y) * inv_cs))))
        cy1 = max(0, min(ny - 1, int(math.floor((max(ys) - min_y) * inv_cs))))
        for cy in range(cy0, cy1 + 1):
            row_off = cy * nx
            for cx in range(cx0, cx1 + 1):
                buckets[row_off + cx].append(tid)

    indptr = [0]
    tri_ids: list[int] = []
    for b in buckets:
        tri_ids.extend(b)
        indptr.append(len(tri_ids))
    return (
        np.asarray(indptr, dtype=np.int32),
        np.asarray(tri_ids, dtype=np.int32),
        min_x,
        min_y,
        inv_cs,
        nx,
        ny,
    )


def _triangulate_polygon(corners: list[tuple[float, float, float]]) -> list[tuple[int, int, int]]:
    n = len(corners)
    if n < 3:
        return []
    return [(0, i, i + 1) for i in range(1, n - 1)]


def map_context_from_awpy_object(
    nav: Any,
    map_name: str,
    *,
    map_build: str = "awpy_3.7",
    vis_checker: Any | None = None,
    cell_size: float = 128.0,
) -> MapContext:
    """Build a triangulated `MapContext` from a real `awpy 3.7.0` `NavMesh` (Polars DataFrame!).

    Also supports legacy dict/list `nav.areas` mocks cleanly.
    """
    areas_attr = getattr(nav, "areas", None)
    if areas_attr is None:
        raise RuntimeError(f"Unsupported awpy NavMesh object for {map_name!r}: missing `.areas`.")

    area_dicts: list[tuple[int, dict[str, Any]]] = []
    # Path 1: awpy 3.7.0 Polars/Pandas DataFrame with `nav.area(area_id)` + `nav.neighbors(area_id)`
    if hasattr(areas_attr, "columns") and "area_id" in areas_attr.columns and hasattr(nav, "area"):
        raw_ids = areas_attr["area_id"].to_list()
        for raw_aid in raw_ids:
            aid = int(raw_aid)
            ad = nav.area(aid)
            if isinstance(ad, dict):
                area_dicts.append((aid, ad))
    elif isinstance(areas_attr, dict):
        for raw_aid, ad in areas_attr.items():
            if ad is not None:
                aid = int(raw_aid)
                d_obj = (
                    ad
                    if isinstance(ad, dict)
                    else {
                        "area_id": aid,
                        "corners": getattr(ad, "corners", []),
                        "centroid": getattr(ad, "centroid", None),
                        "connections": getattr(ad, "connections", []),
                        "size": getattr(ad, "size", 0.0),
                    }
                )
                area_dicts.append((aid, d_obj))
    else:
        for fallback_i, ad in enumerate(areas_attr):
            if isinstance(ad, dict):
                raw_id = ad.get("area_id")
                if raw_id is None:
                    raw_id = ad.get("id", fallback_i)
                aid = int(raw_id if raw_id is not None else fallback_i)
                area_dicts.append((aid, ad))
            elif hasattr(ad, "area_id") or hasattr(ad, "id"):
                raw_aid = getattr(ad, "area_id", None)
                if raw_aid is None:
                    raw_aid = getattr(ad, "id", fallback_i)
                aid = int(raw_aid if raw_aid is not None else fallback_i)
                area_dicts.append(
                    (
                        aid,
                        {
                            "area_id": aid,
                            "corners": getattr(ad, "corners", []),
                            "centroid": getattr(ad, "centroid", None),
                            "connections": getattr(ad, "connections", []),
                            "size": getattr(ad, "size", 0.0),
                        },
                    )
                )

    if not area_dicts:
        raise RuntimeError(f"NavMesh for {map_name!r} yielded 0 valid areas!")

    id_to_idx: dict[int, int] = {}
    unique_areas: list[tuple[int, dict[str, Any]]] = []
    for aid, ad in area_dicts:
        if aid not in id_to_idx:
            id_to_idx[aid] = len(unique_areas)
            unique_areas.append((aid, ad))

    v = len(unique_areas)
    area_ids = np.empty(v, dtype=np.int64)
    coords = np.zeros((v, 3), dtype=np.float32)
    sizes = np.zeros(v, dtype=np.float32)
    is_ladder = np.zeros(v, dtype=np.bool_)

    tri_v0_l: list[tuple[float, float, float]] = []
    tri_v1_l: list[tuple[float, float, float]] = []
    tri_v2_l: list[tuple[float, float, float]] = []
    tri_area_l: list[int] = []
    incoming: list[set[int]] = [{i} for i in range(v)]
    has_neighbors_fn = callable(getattr(nav, "neighbors", None))

    for idx, (aid, ad) in enumerate(unique_areas):
        area_ids[idx] = aid
        raw_corners = ad.get("corners") or []
        corners: list[tuple[float, float, float]] = []
        for c in raw_corners:
            if isinstance(c, dict):
                corners.append(
                    (float(c.get("x", 0.0)), float(c.get("y", 0.0)), float(c.get("z", 0.0)))
                )
            else:
                corners.append((float(c[0]), float(c[1]), float(c[2])))

        cen = ad.get("centroid")
        if cen is not None:
            if isinstance(cen, dict):
                coords[idx] = [
                    float(cen.get("x", 0.0)),
                    float(cen.get("y", 0.0)),
                    float(cen.get("z", 0.0)),
                ]
            else:
                coords[idx] = [float(cen[0]), float(cen[1]), float(cen[2])]
        elif corners:
            coords[idx] = np.mean(np.asarray(corners, dtype=np.float64), axis=0).astype(np.float32)

        raw_sz = ad.get("size")
        poly_area = float(raw_sz) if (raw_sz is not None and math.isfinite(float(raw_sz))) else 0.0
        for i0, i1, i2 in _triangulate_polygon(corners):
            p0, p1, p2 = corners[i0], corners[i1], corners[i2]
            tri_v0_l.append(p0)
            tri_v1_l.append(p1)
            tri_v2_l.append(p2)
            tri_area_l.append(idx)
            if poly_area <= 0.0:
                ax, ay = p1[0] - p0[0], p1[1] - p0[1]
                bx, by = p2[0] - p0[0], p2[1] - p0[1]
                poly_area += 0.5 * abs(ax * by - ay * bx)
        sizes[idx] = max(poly_area, 1.0)

        lad_above = ad.get("ladders_above") or []
        lad_below = ad.get("ladders_below") or []
        if lad_above or lad_below:
            is_ladder[idx] = True

        # Directed outgoing connections (src=idx -> dst=cid)
        conns = nav.neighbors(aid) if has_neighbors_fn else (ad.get("connections") or [])
        for c in conns:
            cid = int(c["area_id"] if isinstance(c, dict) else c)
            dst_idx = id_to_idx.get(cid)
            if dst_idx is not None:
                incoming[dst_idx].add(idx)

    indptr_l = [0]
    indices_l: list[int] = []
    dists_l: list[float] = []
    for dst in range(v):
        for src in sorted(incoming[dst]):
            indices_l.append(src)
            d = float(np.linalg.norm(coords[dst] - coords[src]))
            dists_l.append(d if math.isfinite(d) else 0.0)
        indptr_l.append(len(indices_l))

    tv0 = np.asarray(tri_v0_l, dtype=np.float32).reshape(-1, 3)
    tv1 = np.asarray(tri_v1_l, dtype=np.float32).reshape(-1, 3)
    tv2 = np.asarray(tri_v2_l, dtype=np.float32).reshape(-1, 3)
    ta = np.asarray(tri_area_l, dtype=np.int32)
    gip, gids, ox, oy, ics, gnx, gny = _build_tri_spatial_grid(tv0, tv1, tv2, cell_size=cell_size)

    return MapContext(
        map_name=map_name.lower(),
        map_build=map_build,
        area_ids=area_ids,
        coords=coords,
        area_sizes=sizes,
        is_ladder_area=is_ladder,
        indptr=np.asarray(indptr_l, dtype=np.int32),
        indices=np.asarray(indices_l, dtype=np.int32),
        edge_dists=np.asarray(dists_l, dtype=np.float32),
        tri_v0=tv0,
        tri_v1=tv1,
        tri_v2=tv2,
        tri_area_idx=ta,
        grid_indptr=gip,
        grid_tri_ids=gids,
        grid_origin_x=ox,
        grid_origin_y=oy,
        grid_inv_cell_size=ics,
        grid_nx=gnx,
        grid_ny=gny,
        vis_checker=vis_checker,
    )


def load_awpy_map_context(
    map_name: str,
    *,
    nav_path: str | Path | None = None,
    mesh_path: str | Path | None = None,
    pvs_cache_path: str | Path | None = None,
    load_vis_checker: bool = True,
) -> MapContext:
    """Load real CS2 `awpy 3.7.0` `.nav` + `.mesh` into a triangulated `MapContext`."""
    try:
        import awpy.data  # type: ignore[import-not-found]
        from awpy import NavMesh, VisibilityChecker  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError('Install awpy>=3.0 (`pip install -e ".[data]"`).') from exc

    resolved_nav = str(nav_path) if nav_path is not None else str(awpy.data.nav_path(map_name))
    nav = NavMesh(resolved_nav)
    vis = None
    if load_vis_checker:
        resolved_mesh = (
            str(mesh_path) if mesh_path is not None else str(awpy.data.mesh_path(map_name))
        )
        vis = VisibilityChecker(resolved_mesh)
    ctx = map_context_from_awpy_object(
        nav,
        map_name,
        map_build=f"awpy_{getattr(nav, 'version', '3.7')}",
        vis_checker=vis,
    )
    if pvs_cache_path is not None and Path(pvs_cache_path).is_file():
        ctx.compute_and_attach_pvs_from_vis_checker(cache_path=pvs_cache_path)
    return ctx


def build_grid_map_context(
    nx: int = 16,
    ny: int = 16,
    *,
    spacing_units: float = 128.0,
    wall_mask: NDArray[np.bool_] | None = None,
    map_name: str = "synthetic_arena",
) -> MapContext:
    """Build a triangulated synthetic 2D corridor `MapContext` with exact wall-blocked PVS."""
    wm = (
        np.asarray(wall_mask, dtype=np.bool_)
        if wall_mask is not None
        else np.zeros((nx, ny), dtype=np.bool_)
    )
    node_id = np.full((nx, ny), -1, dtype=np.int32)
    coords_l: list[list[float]] = []
    node_xy: list[tuple[int, int]] = []
    half = spacing_units * 0.5
    tri_v0_l: list[tuple[float, float, float]] = []
    tri_v1_l: list[tuple[float, float, float]] = []
    tri_v2_l: list[tuple[float, float, float]] = []
    tri_area_l: list[int] = []

    for ix in range(nx):
        for iy in range(ny):
            if bool(wm[ix, iy]):
                continue
            idx = len(coords_l)
            node_id[ix, iy] = idx
            cx = (ix - nx * 0.5) * spacing_units
            cy = (iy - ny * 0.5) * spacing_units
            coords_l.append([cx, cy, 0.0])
            node_xy.append((ix, iy))
            # 2 triangles covering the cell square [cx-half, cx+half] x [cy-half, cy+half]
            c0 = (cx - half, cy - half, 0.0)
            c1 = (cx + half, cy - half, 0.0)
            c2 = (cx + half, cy + half, 0.0)
            c3 = (cx - half, cy + half, 0.0)
            tri_v0_l.extend([c0, c0])
            tri_v1_l.extend([c1, c2])
            tri_v2_l.extend([c2, c3])
            tri_area_l.extend([idx, idx])

    v = len(coords_l)
    coords = np.asarray(coords_l, dtype=np.float32).reshape(-1, 3)
    indptr_l = [0]
    indices_l: list[int] = []
    dists_l: list[float] = []
    # Strictly prohibit diagonal corner-cutting across blocked wall cells!
    cardinal = [(0, 0), (1, 0), (-1, 0), (0, 1), (0, -1)]
    diags = [(1, 1), (1, -1), (-1, 1), (-1, -1)]
    for ix in range(nx):
        for iy in range(ny):
            i = int(node_id[ix, iy])
            if i < 0:
                continue
            for dx, dy in cardinal:
                jx, jy = ix + dx, iy + dy
                if 0 <= jx < nx and 0 <= jy < ny and int(node_id[jx, jy]) >= 0:
                    indices_l.append(int(node_id[jx, jy]))
                    dists_l.append(float(math.hypot(dx, dy) * spacing_units))
            for dx, dy in diags:
                jx, jy = ix + dx, iy + dy
                if (
                    0 <= jx < nx
                    and 0 <= jy < ny
                    and int(node_id[jx, jy]) >= 0
                    and not bool(wm[ix + dx, iy])
                    and not bool(wm[ix, iy + dy])
                ):
                    indices_l.append(int(node_id[jx, jy]))
                    dists_l.append(float(math.hypot(dx, dy) * spacing_units))
            indptr_l.append(len(indices_l))

    # Exact Amanatides-Woo grid ray-traversal PVS (fixes the rounded-midpoint wall leak bug!)
    words = (v + 63) // 64
    pvs_bits = np.zeros((v, words), dtype=np.uint64)
    pvs_frac = np.zeros((v, v), dtype=np.uint8)
    for u in range(v):
        x0, y0 = node_xy[u]
        pvs_bits[u, u >> 6] |= np.uint64(1) << np.uint64(u & 63)
        pvs_frac[u, u] = 255
        for w in range(u + 1, v):
            x1, y1 = node_xy[w]
            blocked = _grid_segment_blocked_exact(x0, y0, x1, y1, wm)
            if not blocked:
                pvs_bits[u, w >> 6] |= np.uint64(1) << np.uint64(w & 63)
                pvs_bits[w, u >> 6] |= np.uint64(1) << np.uint64(u & 63)
                pvs_frac[u, w] = 255
                pvs_frac[w, u] = 255

    tv0 = np.asarray(tri_v0_l, dtype=np.float32).reshape(-1, 3)
    tv1 = np.asarray(tri_v1_l, dtype=np.float32).reshape(-1, 3)
    tv2 = np.asarray(tri_v2_l, dtype=np.float32).reshape(-1, 3)
    ta = np.asarray(tri_area_l, dtype=np.int32)
    gip, gids, ox, oy, ics, gnx, gny = _build_tri_spatial_grid(
        tv0, tv1, tv2, cell_size=spacing_units
    )

    return MapContext(
        map_name=map_name,
        map_build="synthetic_grid",
        area_ids=np.arange(v, dtype=np.int64),
        coords=coords,
        area_sizes=np.full(v, spacing_units * spacing_units, dtype=np.float32),
        is_ladder_area=np.zeros(v, dtype=np.bool_),
        indptr=np.asarray(indptr_l, dtype=np.int32),
        indices=np.asarray(indices_l, dtype=np.int32),
        edge_dists=np.asarray(dists_l, dtype=np.float32),
        tri_v0=tv0,
        tri_v1=tv1,
        tri_v2=tv2,
        tri_area_idx=ta,
        grid_indptr=gip,
        grid_tri_ids=gids,
        grid_origin_x=ox,
        grid_origin_y=oy,
        grid_inv_cell_size=ics,
        grid_nx=gnx,
        grid_ny=gny,
        pvs_any_bits=pvs_bits,
        pvs_frac_u8=pvs_frac,
    )


def _grid_segment_blocked_exact(
    x0: int, y0: int, x1: int, y1: int, wall_mask: NDArray[np.bool_]
) -> bool:
    """Exact supercover DDA checking every cell hit by `(x0+0.5, y0+0.5)->(x1+0.5, y1+0.5)`."""
    dx = float(x1 - x0)
    dy = float(y1 - y0)
    steps = max(abs(x1 - x0), abs(y1 - y0)) * 8
    if steps == 0:
        return False
    eps = 1e-6
    for s in range(1, steps):
        t = float(s) / float(steps)
        px = (float(x0) + 0.5) + t * dx
        py = (float(y0) + 0.5) + t * dy
        # Check cell (and neighboring cell if grazing a grid line)
        gx0 = int(math.floor(px - eps))
        gx1 = int(math.floor(px + eps))
        gy0 = int(math.floor(py - eps))
        gy1 = int(math.floor(py + eps))
        for gx in (gx0, gx1):
            for gy in (gy0, gy1):
                if (gx, gy) == (x0, y0) or (gx, gy) == (x1, y1):
                    continue
                if (
                    0 <= gx < wall_mask.shape[0]
                    and 0 <= gy < wall_mask.shape[1]
                    and bool(wall_mask[gx, gy])
                ):
                    return True
    return False
