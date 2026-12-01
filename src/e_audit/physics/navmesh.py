"""CS2 NavMesh Graph with exact Neumann wall boundaries & optional Rust awpy integration."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from e_audit.native.accel import nav_build_transitions, nearest_nodes_batch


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
        return nearest_nodes_batch(np.asarray(positions, dtype=np.float32), self.coords)

    def build_transitions(
        self,
        *,
        stay_prob: float = 0.35,
        step_scale_units: float = 180.0,
    ) -> tuple[NDArray[np.float64], NDArray[np.int32], NDArray[np.int32], NDArray[np.float64]]:
        """Build column-stochastic forward log-weights AND outgoing transpose CSR in C++20."""
        return nav_build_transitions(
            self.indptr,
            self.indices,
            self.edge_dists,
            stay_prob=stay_prob,
            step_scale_units=step_scale_units,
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
        counts = np.bincount(self.indices, minlength=v).astype(np.int32)
        t_indptr = np.zeros(v + 1, dtype=np.int32)
        np.cumsum(counts, out=t_indptr[1:])

        t_indices = np.empty(self.num_edges, dtype=np.int32)
        t_log_w = np.empty(self.num_edges, dtype=np.float64)
        cursor = t_indptr[:-1].copy()
        for i in range(v):
            s, e = int(self.indptr[i]), int(self.indptr[i + 1])
            for k in range(s, e):
                j = int(self.indices[k])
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
    node_id_map = np.full((nx, ny), -1, dtype=np.int32)
    coords_list: list[list[float]] = []
    for ix in range(nx):
        for iy in range(ny):
            if wall_mask is not None and bool(wall_mask[ix, iy]):
                continue
            node_id_map[ix, iy] = len(coords_list)
            coords_list.append(
                [(ix - nx * 0.5) * spacing_units, (iy - ny * 0.5) * spacing_units, 0.0]
            )

    coords = np.asarray(coords_list, dtype=np.float32)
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
                        dists_list.append(float(math.hypot(dx, dy) * spacing_units))
            indptr_list.append(len(indices_list))

    return NavGraph(
        map_name=map_name,
        coords=coords,
        indptr=np.asarray(indptr_list, dtype=np.int32),
        indices=np.asarray(indices_list, dtype=np.int32),
        edge_dists=np.asarray(dists_list, dtype=np.float32),
        area_ids=np.arange(v, dtype=np.int64),
    )


def load_awpy_navgraph(map_name: str, nav_path: str | None = None) -> NavGraph:
    """Load an official CS2 NavMesh via `awpy.NavMesh` into our sparse CSR `NavGraph`."""
    try:
        from awpy import NavMesh  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError("Install awpy (`pip install awpy`) to load real CS2 NavMeshes.") from exc

    nav = NavMesh(nav_path) if nav_path is not None else NavMesh(map_name)
    areas = getattr(nav, "areas", None)
    if areas is None:
        raise RuntimeError(f"Unsupported awpy NavMesh object for {map_name!r}; expected `.areas`.")

    area_items = list(areas.items()) if isinstance(areas, dict) else [(a.area_id, a) for a in areas]
    id_to_idx: dict[int, int] = {}
    coords_list: list[list[float]] = []
    area_ids: list[int] = []

    for aid, area in area_items:
        id_to_idx[int(aid)] = len(coords_list)
        area_ids.append(int(aid))
        centroid = getattr(area, "centroid", None)
        if centroid is not None:
            coords_list.append([float(centroid[0]), float(centroid[1]), float(centroid[2])])
        else:
            corners = np.asarray(area.corners, dtype=np.float32)
            c = corners.mean(axis=0)
            coords_list.append([float(c[0]), float(c[1]), float(c[2])])

    coords = np.asarray(coords_list, dtype=np.float32)
    n_nodes = len(area_items)
    # Build INCOMING CSR (indptr[dst] -> src) so directed one-way CS2 drop-downs stay exact.
    incoming: list[set[int]] = [{i} for i in range(n_nodes)]
    for src, (_aid, area) in enumerate(area_items):
        for conn in getattr(area, "connections", ()):
            cid = int(getattr(conn, "area_id", conn))
            if cid in id_to_idx:
                incoming[id_to_idx[cid]].add(src)

    # Wire bidirectional NavMeshLadder links when exposed by awpy
    ladders = getattr(nav, "ladders", None)
    if ladders:
        ladder_iter = ladders.values() if isinstance(ladders, dict) else ladders
        for lad in ladder_iter:
            top_a = getattr(lad, "top_forward_area", getattr(lad, "top_area_id", None))
            bot_a = getattr(lad, "bottom_area", getattr(lad, "bottom_area_id", None))
            if top_a is not None and bot_a is not None:
                t_id = int(getattr(top_a, "area_id", top_a))
                b_id = int(getattr(bot_a, "area_id", bot_a))
                if t_id in id_to_idx and b_id in id_to_idx:
                    ti, bi = id_to_idx[t_id], id_to_idx[b_id]
                    incoming[ti].add(bi)
                    incoming[bi].add(ti)

    indptr_list = [0]
    indices_list: list[int] = []
    dists_list: list[float] = []
    for dst in range(n_nodes):
        for src in sorted(incoming[dst]):
            indices_list.append(src)
            dists_list.append(float(np.linalg.norm(coords[dst] - coords[src])))
        indptr_list.append(len(indices_list))

    return NavGraph(
        map_name=map_name,
        coords=coords,
        indptr=np.asarray(indptr_list, dtype=np.int32),
        indices=np.asarray(indices_list, dtype=np.int32),
        edge_dists=np.asarray(dists_list, dtype=np.float32),
        area_ids=np.asarray(area_ids, dtype=np.int64),
    )
