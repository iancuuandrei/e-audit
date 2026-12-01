"""CS2 NavMesh Graph with exact Neumann wall boundaries & optional Rust awpy integration."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from e_audit.native.accel import nav_build_transitions, nearest_nodes_batch


def _safe_int_opt(val: Any) -> int | None:
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, (int, np.integer)):
        return int(val)
    if isinstance(val, (float, np.floating)):
        f = float(val)
        return int(f) if math.isfinite(f) else None
    try:
        f = float(val)
        return int(f) if math.isfinite(f) else None
    except (TypeError, ValueError):
        return None


def _extract_point3(obj: Any) -> list[float] | None:
    """Extract a finite [x, y, z] point from sequence, dict, or object with .x/.y/.z."""
    if obj is None:
        return None
    if isinstance(obj, dict):
        if "x" in obj and "y" in obj:
            vals = [obj.get("x", 0.0), obj.get("y", 0.0), obj.get("z", 0.0)]
        else:
            return None
    elif hasattr(obj, "x") and hasattr(obj, "y"):
        vals = [getattr(obj, "x", 0.0), getattr(obj, "y", 0.0), getattr(obj, "z", 0.0)]
    else:
        try:
            arr = np.asarray(obj, dtype=np.float64).reshape(-1)
        except (TypeError, ValueError):
            return None
        if arr.size < 2:
            return None
        vals = [float(arr[0]), float(arr[1]), float(arr[2]) if arr.size >= 3 else 0.0]
    out: list[float] = []
    for v in vals:
        try:
            fv = float(v)
        except (TypeError, ValueError):
            fv = 0.0
        out.append(fv if math.isfinite(fv) else 0.0)
    return out


def _extract_area_coord(area: Any) -> list[float]:
    """Extract finite 3D center from an awpy NavMesh area (centroid, corners, or fallback)."""
    if area is None:
        return [0.0, 0.0, 0.0]
    centroid = area.get("centroid") if isinstance(area, dict) else getattr(area, "centroid", None)
    pt = _extract_point3(centroid)
    if pt is not None:
        return pt

    corners = area.get("corners") if isinstance(area, dict) else getattr(area, "corners", None)
    if corners is not None:
        pts: list[list[float]] = []
        try:
            for c in corners:
                p = _extract_point3(c)
                if p is not None:
                    pts.append(p)
        except TypeError:
            pass
        if pts:
            mean_c = np.mean(np.asarray(pts, dtype=np.float64), axis=0)
            return [
                float(mean_c[0]) if math.isfinite(float(mean_c[0])) else 0.0,
                float(mean_c[1]) if math.isfinite(float(mean_c[1])) else 0.0,
                float(mean_c[2]) if math.isfinite(float(mean_c[2])) else 0.0,
            ]

    center = area.get("center") if isinstance(area, dict) else getattr(area, "center", None)
    pt_c = _extract_point3(center)
    if pt_c is not None:
        return pt_c
    return [0.0, 0.0, 0.0]


def _extract_area_id(obj: Any) -> int | None:
    if obj is None:
        return None
    if isinstance(obj, dict):
        for k in ("area_id", "id"):
            if k in obj and obj[k] is not None:
                return _safe_int_opt(obj[k])
        return None
    for attr in ("area_id", "id"):
        val = getattr(obj, attr, None)
        if val is not None:
            return _safe_int_opt(val)
    return _safe_int_opt(obj)


def _extract_ladder_end(lad: Any, keys: tuple[str, ...]) -> int | None:
    if lad is None:
        return None
    for k in keys:
        val = lad.get(k) if isinstance(lad, dict) else getattr(lad, k, None)
        if val is not None:
            eid = _extract_area_id(val)
            if eid is not None:
                return eid
    return None


@dataclass
class NavGraph:
    """Sparse directed/undirected CS2 NavMesh graph in CSR format.

    Each node represents a walkable nav-area center (x, y, z) in CS2 Hammer units.
    Edges connect strictly navigable adjacent areas so transition propagation obeys
    exact zero-flux Neumann wall boundary conditions (zero mass leaks through walls).
    """

    map_name: str
    coords: NDArray[np.float32]        # (V, 3) Hammer units
    indptr: NDArray[np.int32]          # (V + 1,) CSR incoming-neighbor pointers
    indices: NDArray[np.int32]         # (E,) CSR source node indices
    edge_dists: NDArray[np.float32]    # (E,) Euclidean step length in Hammer units
    area_ids: NDArray[np.int64]        # (V,) original CS2 nav area IDs

    @property
    def num_nodes(self) -> int:
        return int(self.coords.shape[0])

    @property
    def num_edges(self) -> int:
        return int(self.indices.shape[0])

    def nearest_nodes(self, positions: NDArray[np.float32]) -> NDArray[np.int32]:
        """Map arbitrary (..., 3) world coordinates to nearest walkable NavMesh node indices."""
        pos = np.asarray(positions, dtype=np.float32)
        if pos.size == 0:
            return np.empty(pos.shape[:-1], dtype=np.int32)
        if self.num_nodes == 0:
            raise ValueError(f"NavGraph {self.map_name!r} has 0 nodes; cannot map nearest nodes.")
        clean_pos = np.nan_to_num(pos, nan=0.0, posinf=1e6, neginf=-1e6)
        return nearest_nodes_batch(clean_pos, self.coords)

    def build_transitions(
        self,
        *,
        stay_prob: float = 0.35,
        step_scale_units: float = 180.0,
    ) -> tuple[NDArray[np.float64], NDArray[np.int32], NDArray[np.int32], NDArray[np.float64]]:
        """Build column-stochastic forward log-weights AND outgoing transpose CSR in C++20."""
        v = self.num_nodes
        if v == 0 or self.num_edges == 0:
            return (
                np.empty(0, dtype=np.float64),
                np.zeros(v + 1, dtype=np.int32),
                np.empty(0, dtype=np.int32),
                np.empty(0, dtype=np.float64),
            )
        safe_stay = float(np.clip(stay_prob, 0.0, 1.0)) if math.isfinite(stay_prob) else 0.35
        safe_scale = (
            max(float(step_scale_units), 1e-6)
            if math.isfinite(step_scale_units) and step_scale_units > 0.0
            else 180.0
        )
        return nav_build_transitions(
            self.indptr,
            self.indices,
            self.edge_dists,
            stay_prob=safe_stay,
            step_scale_units=safe_scale,
        )

    def build_log_transition_weights(
        self,
        *,
        stay_prob: float = 0.35,
        step_scale_units: float = 180.0,
    ) -> NDArray[np.float64]:
        """Build column-stochastic log transition weights log P(i | j)."""
        fwd_lw, _, _, _ = self.build_transitions(
            stay_prob=stay_prob, step_scale_units=step_scale_units
        )
        return fwd_lw

    def transpose_csr(
        self, log_weights: NDArray[np.float64]
    ) -> tuple[NDArray[np.int32], NDArray[np.int32], NDArray[np.float64]]:
        """Build outgoing CSR (for backward pass: sum_i P(i | j) phi_{t+1}(i))."""
        v = self.num_nodes
        if v == 0 or self.num_edges == 0:
            return (
                np.zeros(v + 1, dtype=np.int32),
                np.empty(0, dtype=np.int32),
                np.empty(0, dtype=np.float64),
            )
        valid_mask = (self.indices >= 0) & (self.indices < v)
        counts = np.bincount(self.indices[valid_mask], minlength=v).astype(np.int32)
        t_indptr = np.zeros(v + 1, dtype=np.int32)
        np.cumsum(counts, out=t_indptr[1:])

        n_valid = int(t_indptr[-1])
        t_indices = np.empty(n_valid, dtype=np.int32)
        t_log_w = np.empty(n_valid, dtype=np.float64)
        cursor = t_indptr[:-1].copy()
        for i in range(v):
            s, e = int(self.indptr[i]), int(self.indptr[i + 1])
            for k in range(s, e):
                j = int(self.indices[k])
                if 0 <= j < v:
                    pos = int(cursor[j])
                    t_indices[pos] = i
                    t_log_w[pos] = log_weights[k]
                    cursor[j] += 1
        return t_indptr, t_indices, t_log_w


def build_grid_navgraph(
    nx: int = 16,
    ny: int = 16,
    *,
    spacing_units: float = 128.0,
    wall_mask: NDArray[np.bool_] | None = None,
    map_name: str = "synthetic_arena",
) -> NavGraph:
    """Build a synthetic 2D/3D corridor NavMesh with optional solid walls (for fast CI/unit tests).

    `wall_mask[ix, iy] == True` removes that tile so probability cannot cross solid walls.
    """
    if nx < 0 or ny < 0:
        raise ValueError(f"Grid dimensions must be non-negative, got ({nx}, {ny}).")
    if nx == 0 or ny == 0:
        return NavGraph(
            map_name=map_name,
            coords=np.zeros((0, 3), dtype=np.float32),
            indptr=np.zeros(1, dtype=np.int32),
            indices=np.zeros(0, dtype=np.int32),
            edge_dists=np.zeros(0, dtype=np.float32),
            area_ids=np.zeros(0, dtype=np.int64),
        )
    if wall_mask is not None:
        wm = np.asarray(wall_mask, dtype=np.bool_)
        if wm.shape != (nx, ny):
            raise ValueError(f"wall_mask shape {wm.shape} does not match grid ({nx}, {ny}).")
    else:
        wm = None

    safe_spacing = (
        float(spacing_units)
        if math.isfinite(spacing_units) and spacing_units > 0.0
        else 128.0
    )

    node_id_map = np.full((nx, ny), -1, dtype=np.int32)
    coords_list: list[list[float]] = []
    for ix in range(nx):
        for iy in range(ny):
            if wm is not None and bool(wm[ix, iy]):
                continue
            node_id_map[ix, iy] = len(coords_list)
            coords_list.append(
                [(ix - nx * 0.5) * safe_spacing, (iy - ny * 0.5) * safe_spacing, 0.0]
            )

    if not coords_list:
        return NavGraph(
            map_name=map_name,
            coords=np.zeros((0, 3), dtype=np.float32),
            indptr=np.zeros(1, dtype=np.int32),
            indices=np.zeros(0, dtype=np.int32),
            edge_dists=np.zeros(0, dtype=np.float32),
            area_ids=np.zeros(0, dtype=np.int64),
        )

    coords = np.asarray(coords_list, dtype=np.float32).reshape(-1, 3)
    v = coords.shape[0]
    indptr_list = [0]
    indices_list: list[int] = []
    dists_list: list[float] = []

    neighbors = [(0, 0), (1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)]
    for ix in range(nx):
        for iy in range(ny):
            i = int(node_id_map[ix, iy])
            if i < 0:
                continue
            for dx, dy in neighbors:
                jx, jy = ix + dx, iy + dy
                if 0 <= jx < nx and 0 <= jy < ny:
                    j = int(node_id_map[jx, jy])
                    if j >= 0:
                        indices_list.append(j)
                        dists_list.append(float(math.hypot(dx, dy) * safe_spacing))
            indptr_list.append(len(indices_list))

    return NavGraph(
        map_name=map_name,
        coords=coords,
        indptr=np.asarray(indptr_list, dtype=np.int32),
        indices=np.asarray(indices_list, dtype=np.int32),
        edge_dists=np.asarray(dists_list, dtype=np.float32),
        area_ids=np.arange(v, dtype=np.int64),
    )


def _navgraph_from_awpy_object(nav: Any, map_name: str) -> NavGraph:
    """Convert an `awpy.NavMesh`-like object into a sanitized sparse CSR `NavGraph`."""
    areas = getattr(nav, "areas", None)
    if areas is None:
        raise RuntimeError(f"Unsupported awpy NavMesh object for {map_name!r}; expected `.areas`.")

    raw_items: list[tuple[int, Any]] = []
    if isinstance(areas, dict):
        for raw_aid, area in areas.items():
            if area is None:
                continue
            aid = _safe_int_opt(raw_aid)
            if aid is None:
                aid = _extract_area_id(area)
            if aid is not None:
                raw_items.append((aid, area))
    else:
        for fallback_idx, area in enumerate(areas):
            if area is None:
                continue
            aid = _extract_area_id(area)
            raw_items.append((aid if aid is not None else fallback_idx, area))

    if not raw_items:
        return NavGraph(
            map_name=map_name,
            coords=np.zeros((0, 3), dtype=np.float32),
            indptr=np.zeros(1, dtype=np.int32),
            indices=np.zeros(0, dtype=np.int32),
            edge_dists=np.zeros(0, dtype=np.float32),
            area_ids=np.zeros(0, dtype=np.int64),
        )

    id_to_idx: dict[int, int] = {}
    area_items: list[tuple[int, Any]] = []
    coords_list: list[list[float]] = []
    area_ids: list[int] = []

    for aid, area in raw_items:
        if aid in id_to_idx:
            continue
        id_to_idx[aid] = len(coords_list)
        area_items.append((aid, area))
        area_ids.append(aid)
        coords_list.append(_extract_area_coord(area))

    coords = np.asarray(coords_list, dtype=np.float32).reshape(-1, 3)
    n_nodes = len(area_items)
    # Build INCOMING CSR (indptr[dst] -> src) so directed one-way CS2 drop-downs stay exact.
    # Every node keeps a self-loop so isolated 0-neighbor areas stay column-stochastic.
    incoming: list[set[int]] = [{i} for i in range(n_nodes)]
    for src, (_aid, area) in enumerate(area_items):
        conns = (
            area.get("connections")
            if isinstance(area, dict)
            else getattr(area, "connections", None)
        )
        if not conns:
            continue
        if isinstance(conns, dict):
            conn_iter: Any = conns.values()
        elif isinstance(conns, (list, tuple, set)):
            conn_iter = conns
        else:
            continue
        for conn in conn_iter:
            cid = _extract_area_id(conn)
            if cid is not None and cid in id_to_idx:
                incoming[id_to_idx[cid]].add(src)

    # Wire bidirectional NavMeshLadder links when exposed by awpy (dict, list, or missing)
    ladders = getattr(nav, "ladders", None)
    if ladders:
        if isinstance(ladders, dict):
            ladder_iter: Any = ladders.values()
        elif isinstance(ladders, (list, tuple, set)):
            ladder_iter = ladders
        else:
            ladder_iter = ()
        for lad in ladder_iter:
            t_id = _extract_ladder_end(
                lad, ("top_forward_area", "top_area_id", "top_area", "top_behind_area")
            )
            b_id = _extract_ladder_end(lad, ("bottom_area", "bottom_area_id"))
            if t_id is not None and b_id is not None and t_id in id_to_idx and b_id in id_to_idx:
                ti, bi = id_to_idx[t_id], id_to_idx[b_id]
                incoming[ti].add(bi)
                incoming[bi].add(ti)

    indptr_list = [0]
    indices_list: list[int] = []
    dists_list: list[float] = []
    for dst in range(n_nodes):
        for src in sorted(incoming[dst]):
            indices_list.append(src)
            d = float(np.linalg.norm(coords[dst] - coords[src]))
            dists_list.append(d if math.isfinite(d) else 0.0)
        indptr_list.append(len(indices_list))

    return NavGraph(
        map_name=map_name,
        coords=coords,
        indptr=np.asarray(indptr_list, dtype=np.int32),
        indices=np.asarray(indices_list, dtype=np.int32),
        edge_dists=np.asarray(dists_list, dtype=np.float32),
        area_ids=np.asarray(area_ids, dtype=np.int64),
    )


def load_awpy_navgraph(map_name: str, nav_path: str | None = None) -> NavGraph:
    """Load an official CS2 NavMesh via `awpy.NavMesh` into our sparse CSR `NavGraph`."""
    try:
        from awpy import NavMesh  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError("Install awpy (`pip install awpy`) to load real CS2 NavMeshes.") from exc

    nav = NavMesh(nav_path) if nav_path is not None else NavMesh(map_name)
    return _navgraph_from_awpy_object(nav, map_name)


def build_grid_pvs_bitset(
    nx: int,
    ny: int,
    wall_mask: NDArray[np.bool_],
) -> NDArray[np.uint64]:
    """Compute exact 2D DDA/Bresenham Dual-Bitset PVS `(V, ceil(V/64))` for a grid arena.

    Two walkable cells `(x0, y0)` and `(x1, y1)` have PVS bit = 1 iff no solid wall cell
    intersects the line segment between them (zero wall-leakage!).
    """
    if nx < 0 or ny < 0:
        raise ValueError(f"Grid dimensions must be non-negative, got ({nx}, {ny}).")
    if nx == 0 or ny == 0:
        return np.zeros((0, 0), dtype=np.uint64)
    wm = np.asarray(wall_mask, dtype=np.bool_)
    if wm.shape != (nx, ny):
        raise ValueError(f"wall_mask shape {wm.shape} does not match grid ({nx}, {ny}).")

    node_xy: list[tuple[int, int]] = []
    for ix in range(nx):
        for iy in range(ny):
            if not bool(wm[ix, iy]):
                node_xy.append((ix, iy))
    v = len(node_xy)
    words = (v + 63) // 64
    bits = np.zeros((v, words), dtype=np.uint64)

    for u in range(v):
        x0, y0 = node_xy[u]
        bits[u, u >> 6] |= np.uint64(1) << np.uint64(u & 63)
        for w in range(u + 1, v):
            x1, y1 = node_xy[w]
            steps = max(abs(x1 - x0), abs(y1 - y0)) * 2
            blocked = False
            for s in range(1, steps):
                frac = s / float(steps)
                gx = int(round(x0 + frac * (x1 - x0)))
                gy = int(round(y0 + frac * (y1 - y0)))
                if bool(wm[gx, gy]):
                    blocked = True
                    break
            if not blocked:
                bits[u, w >> 6] |= np.uint64(1) << np.uint64(w & 63)
                bits[w, u >> 6] |= np.uint64(1) << np.uint64(u & 63)
    return bits


def compute_site_affinity(
    apsp_dist: NDArray[np.float32],
    site_a_node: int,
    site_b_node: int,
) -> NDArray[np.float32]:
    """Compute signed bombsite affinity xi(v) = (d_B(v) - d_A(v)) / (d_A(v) + d_B(v)) in [-1, 1]."""
    dist = np.asarray(apsp_dist, dtype=np.float32)
    if dist.ndim != 2 or dist.shape[0] == 0 or dist.shape[1] == 0:
        return np.zeros((0,), dtype=np.float32)
    cols = dist.shape[1]
    a_idx = max(0, min(cols - 1, int(site_a_node)))
    b_idx = max(0, min(cols - 1, int(site_b_node)))
    raw_a = dist[:, a_idx]
    raw_b = dist[:, b_idx]
    d_a = np.where(np.isfinite(raw_a) & (raw_a >= 0.0), raw_a, 5000.0)
    d_b = np.where(np.isfinite(raw_b) & (raw_b >= 0.0), raw_b, 5000.0)
    return np.asarray((d_b - d_a) / np.maximum(d_a + d_b, 1.0), dtype=np.float32)


def fit_dirichlet_pro_transition_prior(
    graph: NavGraph,
    trajectories: list[NDArray[np.int32]],
    *,
    stay_prob: float = 0.35,
    step_scale_units: float = 180.0,
    concentration_alpha0: float = 10.0,
) -> tuple[NDArray[np.float64], NDArray[np.int32], NDArray[np.int32], NDArray[np.float64]]:
    """Estimate CounterStrike-1K empirical meta-transition kernel strictly on valid NavMesh edges.

    Dirichlet smoothing with `concentration_alpha0 * P_phys` strictly preserves exact zero-flux
    Neumann wall boundaries and directed one-way drop-downs while eliminating isotropic pro-meta
    misspecification!
    """
    v = graph.num_nodes
    e_cnt = graph.num_edges
    if v == 0 or e_cnt == 0:
        return (
            np.empty(0, dtype=np.float64),
            np.zeros(v + 1, dtype=np.int32),
            np.empty(0, dtype=np.int32),
            np.empty(0, dtype=np.float64),
        )

    fwd_lw_phys, bwd_ip, bwd_idx, _ = graph.build_transitions(
        stay_prob=stay_prob, step_scale_units=step_scale_units
    )
    fwd_w_phys = np.exp(np.clip(fwd_lw_phys, -50.0, 0.0))
    edge_counts = np.zeros(e_cnt, dtype=np.float64)

    # Map (src, dst) -> incoming edge index k
    edge_lookup: dict[tuple[int, int], int] = {}
    for dst in range(v):
        s_ptr, e_ptr = int(graph.indptr[dst]), int(graph.indptr[dst + 1])
        for k in range(s_ptr, e_ptr):
            src = int(graph.indices[k])
            if 0 <= src < v:
                edge_lookup[(src, dst)] = k

    for traj in trajectories:
        raw = np.asarray(traj).reshape(-1)
        if raw.shape[0] < 2:
            continue
        if np.issubdtype(raw.dtype, np.floating):
            finite = np.isfinite(raw)
            arr = np.where(finite, raw, -1.0).astype(np.int64)
        else:
            arr = raw.astype(np.int64, copy=False)
        for t in range(arr.shape[0] - 1):
            u, w = int(arr[t]), int(arr[t + 1])
            if 0 <= u < v and 0 <= w < v:
                k_opt = edge_lookup.get((u, w))
                if k_opt is not None:
                    edge_counts[k_opt] += 1.0

    alpha0 = (
        float(concentration_alpha0)
        if math.isfinite(concentration_alpha0) and concentration_alpha0 > 0.0
        else 0.0
    )

    # Column-normalize outgoing transitions per source node j
    out_mass = np.zeros(v, dtype=np.float64)
    unnorm = edge_counts + alpha0 * fwd_w_phys
    for k in range(e_cnt):
        src = int(graph.indices[k])
        if 0 <= src < v:
            out_mass[src] += unnorm[k]

    fwd_lw_pro = np.empty(e_cnt, dtype=np.float64)
    for k in range(e_cnt):
        src = int(graph.indices[k])
        if 0 <= src < v and out_mass[src] > 1e-15:
            fwd_lw_pro[k] = math.log(max(unnorm[k] / out_mass[src], 1e-12))
        else:
            # Zero-mass fallback (e.g., concentration_alpha0 <= 0 with zero observed counts)
            fwd_lw_pro[k] = float(fwd_lw_phys[k])

    # Synchronize outgoing transpose CSR weights cleanly (handles zero-degree nodes)
    bwd_lw_pro = np.empty(bwd_idx.shape[0], dtype=np.float64)
    for src in range(v):
        for pos in range(int(bwd_ip[src]), int(bwd_ip[src + 1])):
            dst = int(bwd_idx[pos])
            k_opt = edge_lookup.get((src, dst))
            bwd_lw_pro[pos] = fwd_lw_pro[k_opt] if k_opt is not None else -27.631021115928547
    return fwd_lw_pro, bwd_ip, bwd_idx, bwd_lw_pro
