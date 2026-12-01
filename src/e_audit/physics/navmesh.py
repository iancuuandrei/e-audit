"""CS2 NavMesh Graph with exact Neumann wall boundaries & optional Rust awpy integration."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray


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
        pts = np.asarray(positions, dtype=np.float32)
        lead = pts.shape[:-1]
        flat = pts.reshape(-1, 3)
        # Vectorized squared Euclidean distance (fast for V <= 4,000)
        diff = flat[:, None, :] - self.coords[None, :, :]
        d2 = np.sum(diff * diff, axis=-1)
        idx = np.argmin(d2, axis=-1).astype(np.int32)
        return idx.reshape(lead)

    def build_log_transition_weights(
        self,
        *,
        stay_prob: float = 0.35,
        step_scale_units: float = 180.0,
    ) -> NDArray[np.float64]:
        """Build column-stochastic (probability-conserving) log transition weights log P(i | j).

        Wait: CSR stores incoming edges j -> i at row i. For exact forward probability
        conservation sum_i P(i | j) = 1, we normalize outgoing probabilities from each source j.
        """
        v = self.num_nodes
        out_raw = np.zeros(self.num_edges, dtype=np.float64)
        out_sum = np.zeros(v, dtype=np.float64)

        for i in range(v):
            s, e = int(self.indptr[i]), int(self.indptr[i + 1])
            for k in range(s, e):
                j = int(self.indices[k])
                if j == i:
                    w = stay_prob
                else:
                    w = (1.0 - stay_prob) * math.exp(-float(self.edge_dists[k]) / step_scale_units)
                out_raw[k] = max(w, 1e-12)
                out_sum[j] += out_raw[k]

        log_w = np.empty(self.num_edges, dtype=np.float64)
        for k in range(self.num_edges):
            j = int(self.indices[k])
            log_w[k] = math.log(out_raw[k] / max(out_sum[j], 1e-12))
        return log_w

    def transpose_csr(
        self, log_weights: NDArray[np.float64]
    ) -> tuple[NDArray[np.int32], NDArray[np.int32], NDArray[np.float64]]:
        """Build outgoing CSR (for backward pass: sum_i P(i | j) phi_{t+1}(i))."""
        v = self.num_nodes
        counts = np.zeros(v, dtype=np.int32)
        for k in range(self.num_edges):
            counts[int(self.indices[k])] += 1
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
    indptr_list = [0]
    indices_list: list[int] = []
    dists_list: list[float] = []

    for i, (_aid, area) in enumerate(area_items):
        # Always include self-loop for stay probability
        adj = {i}
        for conn in getattr(area, "connections", ()):
            cid = int(getattr(conn, "area_id", conn))
            if cid in id_to_idx:
                adj.add(id_to_idx[cid])
        for j in sorted(adj):
            indices_list.append(j)
            dists_list.append(float(np.linalg.norm(coords[i] - coords[j])))
        indptr_list.append(len(indices_list))

    return NavGraph(
        map_name=map_name,
        coords=coords,
        indptr=np.asarray(indptr_list, dtype=np.int32),
        indices=np.asarray(indices_list, dtype=np.int32),
        edge_dists=np.asarray(dists_list, dtype=np.float32),
        area_ids=np.asarray(area_ids, dtype=np.int64),
    )
