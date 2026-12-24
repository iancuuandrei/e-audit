"""Zero-dependency ctypes bindings for Path A C++20 + OpenMP kernels with NumPy fallbacks."""

from __future__ import annotations

import contextlib
import ctypes
import heapq
import math
import os
import platform
import shutil
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

# Prevent libgomp busy-spin contention against PyTorch's OpenMP runtime on CPU
os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")

_K_NEG_INF = -1e30
_K_MAX_FINITE = 1e300


def _register_windows_dll_dirs() -> None:
    if platform.system() != "Windows" or not hasattr(os, "add_dll_directory"):
        return
    for tool in ("g++", "clang++"):
        exe = shutil.which(tool)
        if exe:
            with contextlib.suppress(OSError):
                os.add_dll_directory(str(Path(exe).parent))


def _find_library() -> Path | None:
    ext = ".dll" if platform.system() == "Windows" else ".so"
    prefix = "" if platform.system() == "Windows" else "lib"
    name = f"{prefix}e_audit_native{ext}"
    candidates = [
        Path(__file__).resolve().parents[3] / "native" / name,
        Path.cwd() / "native" / name,
    ]
    for path in candidates:
        if path.is_file():
            return path
    return None


def _ptr_f64(arr: NDArray[np.float64] | None) -> ctypes._Pointer[ctypes.c_double]:
    if arr is not None and arr.size > 0:
        return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
    return ctypes.POINTER(ctypes.c_double)()


def _ptr_f32(arr: NDArray[np.float32] | None) -> ctypes._Pointer[ctypes.c_float]:
    if arr is not None and arr.size > 0:
        return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
    return ctypes.POINTER(ctypes.c_float)()


def _ptr_i32(arr: NDArray[np.int32] | None) -> ctypes._Pointer[ctypes.c_int32]:
    if arr is not None and arr.size > 0:
        return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))
    return ctypes.POINTER(ctypes.c_int32)()


def _ptr_u8(arr: NDArray[np.uint8] | None) -> ctypes._Pointer[ctypes.c_uint8]:
    if arr is not None and arr.size > 0:
        return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))
    return ctypes.POINTER(ctypes.c_uint8)()


def _ptr_u64(arr: NDArray[np.uint64] | None) -> ctypes._Pointer[ctypes.c_uint64]:
    if arr is not None and arr.size > 0:
        return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64))
    return ctypes.POINTER(ctypes.c_uint64)()


def _sanitize_offsets(offsets: NDArray[np.int32], max_len: int) -> NDArray[np.int32]:
    if offsets.size == 0:
        return offsets
    lo = int(np.min(offsets))
    hi = int(np.max(offsets))
    if lo < 0 or hi > max_len:
        return np.ascontiguousarray(np.clip(offsets, 0, max_len), dtype=np.int32)
    return offsets


def _clamp_finite_signed(x: float, limit: float = _K_MAX_FINITE) -> float:
    if math.isnan(x):
        return 0.0
    if x > limit:
        return limit
    if x < -limit:
        return -limit
    return x


class _NativeBackend:
    def __init__(self) -> None:
        self._lib: ctypes.CDLL | None = None
        self._lib_path: Path | None = None
        path = _find_library()
        if path is not None:
            _register_windows_dll_dirs()
            try:
                lib = ctypes.CDLL(str(path))
                p_f64 = ctypes.POINTER(ctypes.c_double)
                p_f32 = ctypes.POINTER(ctypes.c_float)
                p_i32 = ctypes.POINTER(ctypes.c_int32)
                p_u8 = ctypes.POINTER(ctypes.c_uint8)
                p_u64 = ctypes.POINTER(ctypes.c_uint64)

                lib.e_audit_locate_polygon_batch.argtypes = [
                    p_f32,
                    p_i32,
                    ctypes.c_int64,
                    p_f32,
                    p_f32,
                    p_f32,
                    p_i32,
                    ctypes.c_int64,
                    p_i32,
                    p_i32,
                    ctypes.c_float,
                    ctypes.c_float,
                    ctypes.c_float,
                    ctypes.c_int32,
                    ctypes.c_int32,
                    ctypes.c_double,
                    ctypes.c_double,
                    ctypes.c_double,
                    p_i32,
                    p_f32,
                    p_f32,
                    p_u8,
                ]
                lib.e_audit_locate_polygon_batch.restype = None

                lib.e_audit_sinkhorn_double_norm.argtypes = [
                    p_f64,
                    p_f64,
                    p_f64,
                    ctypes.c_int64,
                    ctypes.c_int32,
                    ctypes.c_int32,
                    ctypes.c_int32,
                    ctypes.c_double,
                    p_f64,
                    p_f64,
                ]
                lib.e_audit_sinkhorn_double_norm.restype = None

                lib.e_audit_cusum_batch.argtypes = [
                    p_f64,
                    ctypes.c_int64,
                    ctypes.c_int64,
                    ctypes.c_double,
                    p_f64,
                    p_f64,
                ]
                lib.e_audit_cusum_batch.restype = None

                lib.e_audit_sparse_toggle_trajectory.argtypes = [
                    p_f64,
                    ctypes.c_int64,
                    ctypes.c_int64,
                    p_f64,
                    p_f64,
                    ctypes.c_int32,
                    p_f64,
                    p_f64,
                    p_f64,
                ]
                lib.e_audit_sparse_toggle_trajectory.restype = None

                lib.e_audit_csr_log_step.argtypes = [
                    p_i32,
                    p_i32,
                    p_f64,
                    p_f64,
                    ctypes.c_int64,
                    p_f64,
                ]
                lib.e_audit_csr_log_step.restype = None

                lib.e_audit_nav_build_transitions.argtypes = [
                    p_i32,
                    p_i32,
                    p_f32,
                    ctypes.c_int64,
                    ctypes.c_int64,
                    ctypes.c_double,
                    ctypes.c_double,
                    p_f64,
                    p_i32,
                    p_i32,
                    p_f64,
                ]
                lib.e_audit_nav_build_transitions.restype = None

                lib.e_audit_nearest_nodes.argtypes = [
                    p_f32,
                    ctypes.c_int64,
                    p_f32,
                    ctypes.c_int64,
                    p_i32,
                ]
                lib.e_audit_nearest_nodes.restype = None

                lib.e_audit_sb_rabiner_sample_round.argtypes = [
                    p_i32,
                    p_i32,
                    p_f64,
                    p_i32,
                    p_i32,
                    p_f64,
                    p_f64,
                    p_i32,
                    p_f64,
                    ctypes.c_int64,
                    ctypes.c_int64,
                    ctypes.c_int64,
                    ctypes.c_uint64,
                    p_i32,
                    p_f64,
                    p_f64,
                    p_i32,
                ]
                lib.e_audit_sb_rabiner_sample_round.restype = None

                lib.e_audit_pmbm_exact5.argtypes = [
                    p_f64,
                    ctypes.c_int64,
                    ctypes.c_int32,
                    p_f64,
                ]
                lib.e_audit_pmbm_exact5.restype = None

                lib.e_audit_team_potentials_pvs_round.argtypes = [
                    p_f32,
                    ctypes.c_int64,
                    p_u64,
                    p_u8,
                    ctypes.c_int32,
                    p_i32,
                    p_f32,
                    p_f32,
                    p_f32,
                    p_f32,
                    p_u8,
                    p_f32,
                    ctypes.c_int64,
                    ctypes.c_int32,
                    p_f32,
                    p_i32,
                    p_f32,
                    p_i32,
                    p_f32,
                    p_f32,
                    p_i32,
                    p_i32,
                    ctypes.c_double,
                    ctypes.c_double,
                    ctypes.c_double,
                    ctypes.c_double,
                    ctypes.c_double,
                    ctypes.c_double,
                    ctypes.c_double,
                    ctypes.c_double,
                    p_f64,
                ]
                lib.e_audit_team_potentials_pvs_round.restype = None

                lib.e_audit_nav_apsp.argtypes = [
                    p_i32,
                    p_i32,
                    p_f32,
                    ctypes.c_int64,
                    p_f32,
                    p_i32,
                ]
                lib.e_audit_nav_apsp.restype = None

                lib.e_audit_occluded_align_scores.argtypes = [
                    p_f32,
                    p_f32,
                    p_f32,
                    p_f32,
                    p_u8,
                    ctypes.c_int64,
                    ctypes.c_int64,
                    ctypes.c_double,
                    p_f64,
                ]
                lib.e_audit_occluded_align_scores.restype = None

                lib.e_audit_kinetic_ctmc_step.argtypes = [
                    p_i32,
                    p_i32,
                    p_f64,
                    p_f64,
                    ctypes.c_int64,
                    ctypes.c_double,
                    ctypes.c_int32,
                    p_f64,
                ]
                lib.e_audit_kinetic_ctmc_step.restype = None

                self._lib = lib
                self._lib_path = path
            except (OSError, AttributeError):
                self._lib = None
                self._lib_path = None

    @property
    def available(self) -> bool:
        return self._lib is not None

    @property
    def lib_path(self) -> Path | None:
        return self._lib_path

    @property
    def lib(self) -> ctypes.CDLL:
        assert self._lib is not None
        return self._lib


_BACKEND = _NativeBackend()


def native_available() -> bool:
    """Return True if the compiled C++20 + OpenMP library is loaded."""
    return _BACKEND.available


def native_backend_info() -> dict[str, str | bool]:
    """Explicit backend identity (avoids silent fallback surprises in benchmarks)."""
    return {
        "native_loaded": _BACKEND.available,
        "library_path": str(_BACKEND.lib_path) if _BACKEND.lib_path is not None else "",
    }


def locate_polygon_batch_native(
    queries_xyz: NDArray[np.float32],
    tri_v0: NDArray[np.float32],
    tri_v1: NDArray[np.float32],
    tri_v2: NDArray[np.float32],
    tri_area_idx: NDArray[np.int32],
    grid_indptr: NDArray[np.int32],
    grid_tri_ids: NDArray[np.int32],
    *,
    origin_x: float,
    origin_y: float,
    inv_cell_size: float,
    grid_nx: int,
    grid_ny: int,
    prev_area_idx: NDArray[np.int32] | None = None,
    z_tolerance: float = 18.0,
    z_airborne_max: float = 160.0,
    snap_radius_xy: float = 24.0,
    use_native: bool = True,
) -> tuple[NDArray[np.int32], NDArray[np.float32], NDArray[np.float32], NDArray[np.uint8]]:
    """Exact 3D point-in-triangle + barycentric surface Z + XY edge snap via spatial grid."""
    q_arr = np.ascontiguousarray(queries_xyz, dtype=np.float32)
    orig_shape = q_arr.shape[:-1]
    if q_arr.ndim < 1 or q_arr.shape[-1] != 3:
        raise ValueError(f"Expected queries_xyz shape (..., 3), got {q_arr.shape}")
    flat_q = q_arr.reshape(-1, 3)
    n_q = int(flat_q.shape[0])

    out_area = np.full(n_q, -1, dtype=np.int32)
    out_bary = np.zeros((n_q, 3), dtype=np.float32)
    out_zres = np.zeros(n_q, dtype=np.float32)
    out_stat = np.full(n_q, 3, dtype=np.uint8)
    if n_q == 0 or tri_v0.shape[0] == 0:
        return (
            out_area.reshape(orig_shape),
            out_bary.reshape(*orig_shape, 3),
            out_zres.reshape(orig_shape),
            out_stat.reshape(orig_shape),
        )

    v0 = np.ascontiguousarray(tri_v0, dtype=np.float32)
    v1 = np.ascontiguousarray(tri_v1, dtype=np.float32)
    v2 = np.ascontiguousarray(tri_v2, dtype=np.float32)
    ta = np.ascontiguousarray(tri_area_idx, dtype=np.int32)
    gip = np.ascontiguousarray(grid_indptr, dtype=np.int32)
    gids = np.ascontiguousarray(grid_tri_ids, dtype=np.int32)
    prev_c = (
        np.ascontiguousarray(prev_area_idx.reshape(-1), dtype=np.int32)
        if prev_area_idx is not None
        else None
    )

    if use_native and _BACKEND.available:
        _BACKEND.lib.e_audit_locate_polygon_batch(
            _ptr_f32(flat_q),
            _ptr_i32(prev_c),
            ctypes.c_int64(n_q),
            _ptr_f32(v0),
            _ptr_f32(v1),
            _ptr_f32(v2),
            _ptr_i32(ta),
            ctypes.c_int64(int(v0.shape[0])),
            _ptr_i32(gip),
            _ptr_i32(gids),
            ctypes.c_float(origin_x),
            ctypes.c_float(origin_y),
            ctypes.c_float(inv_cell_size),
            ctypes.c_int32(grid_nx),
            ctypes.c_int32(grid_ny),
            ctypes.c_double(z_tolerance),
            ctypes.c_double(z_airborne_max),
            ctypes.c_double(snap_radius_xy),
            _ptr_i32(out_area),
            _ptr_f32(out_bary),
            _ptr_f32(out_zres),
            _ptr_u8(out_stat),
        )
    else:
        # Exact Python/NumPy parity fallback (including 3x3 XY edge snap & z_tolerance >= 0)
        bary_eps = -1e-4
        safe_ztol = (
            float(z_tolerance) if (math.isfinite(z_tolerance) and z_tolerance >= 0.0) else 18.0
        )
        safe_zair = (
            float(z_airborne_max)
            if (math.isfinite(z_airborne_max) and z_airborne_max >= safe_ztol)
            else 160.0
        )
        safe_snap = (
            float(snap_radius_xy)
            if (math.isfinite(snap_radius_xy) and snap_radius_xy >= 0.0)
            else 0.0
        )
        n_cells = grid_nx * grid_ny
        max_entries = int(gip[n_cells]) if gip.shape[0] > n_cells else 0

        def _closest_tri_2d(
            qx: float, qy: float, x0: float, y0: float, x1: float, y1: float, x2: float, y2: float
        ) -> tuple[float, float, float, float]:
            def _pe(ax: float, ay: float, bx: float, by: float) -> tuple[float, float]:
                ex, ey = bx - ax, by - ay
                l2 = ex * ex + ey * ey
                t = (
                    max(0.0, min(1.0, ((qx - ax) * ex + (qy - ay) * ey) / l2))
                    if l2 > 1e-12
                    else 0.0
                )
                dx, dy = qx - (ax + t * ex), qy - (ay + t * ey)
                return dx * dx + dy * dy, t

            d01, t01 = _pe(x0, y0, x1, y1)
            d12, t12 = _pe(x1, y1, x2, y2)
            d20, t20 = _pe(x2, y2, x0, y0)
            if d01 <= d12 and d01 <= d20:
                return math.sqrt(d01), 1.0 - t01, t01, 0.0
            if d12 <= d20:
                return math.sqrt(d12), 0.0, 1.0 - t12, t12
            return math.sqrt(d20), t20, 0.0, 1.0 - t20

        for q in range(n_q):
            qx, qy, qz = float(flat_q[q, 0]), float(flat_q[q, 1]), float(flat_q[q, 2])
            if not (math.isfinite(qx) and math.isfinite(qy) and math.isfinite(qz)):
                out_stat[q] = 0
                continue
            cx = int(math.floor((qx - origin_x) * inv_cell_size))
            cy = int(math.floor((qy - origin_y) * inv_cell_size))
            prev_a = int(prev_c[q]) if prev_c is not None else -1
            best_score = math.inf
            best_st = 3

            if 0 <= cx < grid_nx and 0 <= cy < grid_ny:
                cell = cy * grid_nx + cx
                s, e = int(gip[cell]), int(gip[cell + 1])
                if 0 <= s < e <= max_entries:
                    for k in range(s, e):
                        tid = int(gids[k])
                        if not (0 <= tid < v0.shape[0]):
                            continue
                        x0, y0, z0 = float(v0[tid, 0]), float(v0[tid, 1]), float(v0[tid, 2])
                        x1, y1, z1 = float(v1[tid, 0]), float(v1[tid, 1]), float(v1[tid, 2])
                        x2, y2, z2 = float(v2[tid, 0]), float(v2[tid, 1]), float(v2[tid, 2])
                        d00, d01 = x1 - x0, x2 - x0
                        d10, d11 = y1 - y0, y2 - y0
                        det = d00 * d11 - d01 * d10
                        if abs(det) < 1e-9:
                            continue
                        px, py = qx - x0, qy - y0
                        inv_det = 1.0 / det
                        b1 = (px * d11 - d01 * py) * inv_det
                        b2 = (d00 * py - px * d10) * inv_det
                        b0 = 1.0 - b1 - b2
                        if b0 < bary_eps or b1 < bary_eps or b2 < bary_eps:
                            continue
                        cb0, cb1, cb2 = max(0.0, b0), max(0.0, b1), max(0.0, b2)
                        bsum = cb0 + cb1 + cb2
                        nb0, nb1, nb2 = (
                            (cb0 / bsum, cb1 / bsum, cb2 / bsum)
                            if bsum > 0.0
                            else (1 / 3, 1 / 3, 1 / 3)
                        )
                        z_surf = nb0 * z0 + nb1 * z1 + nb2 * z2
                        z_res = qz - z_surf
                        abs_z = abs(z_res)
                        area = int(ta[tid])
                        if abs_z <= safe_ztol:
                            st = 1
                            score = abs_z - (0.5 if (prev_a >= 0 and area == prev_a) else 0.0)
                        elif 0.0 < z_res <= safe_zair:
                            st = 2
                            score = safe_ztol + z_res
                        else:
                            continue
                        if score < best_score:
                            best_score = score
                            best_st = st
                            out_area[q] = area
                            out_bary[q, 0], out_bary[q, 1], out_bary[q, 2] = nb0, nb1, nb2
                            out_zres[q] = z_res
                            out_stat[q] = st

            if best_st != 1 and safe_snap > 0.0:
                for ny in range(max(0, cy - 1), min(grid_ny, cy + 2)):
                    for nx in range(max(0, cx - 1), min(grid_nx, cx + 2)):
                        cell = ny * grid_nx + nx
                        s, e = int(gip[cell]), int(gip[cell + 1])
                        if not (0 <= s < e <= max_entries):
                            continue
                        for k in range(s, e):
                            tid = int(gids[k])
                            if not (0 <= tid < v0.shape[0]):
                                continue
                            x0, y0, z0 = float(v0[tid, 0]), float(v0[tid, 1]), float(v0[tid, 2])
                            x1, y1, z1 = float(v1[tid, 0]), float(v1[tid, 1]), float(v1[tid, 2])
                            x2, y2, z2 = float(v2[tid, 0]), float(v2[tid, 1]), float(v2[tid, 2])
                            d_xy, nb0, nb1, nb2 = _closest_tri_2d(qx, qy, x0, y0, x1, y1, x2, y2)
                            if d_xy > safe_snap:
                                continue
                            z_surf = nb0 * z0 + nb1 * z1 + nb2 * z2
                            z_res = qz - z_surf
                            abs_z = abs(z_res)
                            area = int(ta[tid])
                            if abs_z <= safe_ztol:
                                st = 1
                                score = (
                                    d_xy
                                    + abs_z
                                    - (0.5 if (prev_a >= 0 and area == prev_a) else 0.0)
                                )
                            elif 0.0 < z_res <= safe_zair:
                                st = 2
                                score = safe_ztol + safe_snap + d_xy + z_res
                            else:
                                continue
                            if (st == 1 and best_st != 1) or (st == best_st and score < best_score):
                                best_score = score
                                best_st = st
                                out_area[q] = area
                                out_bary[q, 0], out_bary[q, 1], out_bary[q, 2] = nb0, nb1, nb2
                                out_zres[q] = z_res
                                out_stat[q] = st

    return (
        out_area.reshape(orig_shape),
        out_bary.reshape(*orig_shape, 3),
        out_zres.reshape(orig_shape),
        out_stat.reshape(orig_shape),
    )


def sinkhorn_double_norm_batch(
    g_batch: NDArray[np.float64],
    p_batch: NDArray[np.float64],
    q_batch: NDArray[np.float64],
    *,
    max_iters: int = 40,
    tol: float = 1e-7,
    use_native: bool = True,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Weighted Sinkhorn double normalization for Copula E-Values (arXiv:2612.10837).

    Returns `(H_batch, max_marginal_err)` where `H_batch` has shape `(B, J, L)` satisfying:
      `sum_x q_x * H(a, x) == 1` and `sum_a p_a * H(a, x) == 1`.
    """
    g = np.ascontiguousarray(g_batch, dtype=np.float64)
    p = np.ascontiguousarray(p_batch, dtype=np.float64)
    q = np.ascontiguousarray(q_batch, dtype=np.float64)
    if g.ndim != 3:
        raise ValueError(f"Expected g_batch shape (B, J, L), got {g.shape}")
    b, j_dim, l_dim = g.shape
    if p.shape != (b, j_dim) or q.shape != (b, l_dim):
        raise ValueError(f"Shape mismatch: g={g.shape}, p={p.shape}, q={q.shape}")
    if not (np.all(np.isfinite(g)) and np.all(g > 0.0)):
        raise ValueError("g_batch must be strictly positive and finite")
    if not (np.all(np.isfinite(p)) and np.all(p >= 0.0)) or np.any(np.sum(p, axis=-1) <= 1e-15):
        raise ValueError("p_batch must be finite, non-negative, and sum > 0 per row")
    if not (np.all(np.isfinite(q)) and np.all(q >= 0.0)) or np.any(np.sum(q, axis=-1) <= 1e-15):
        raise ValueError("q_batch must be finite, non-negative, and sum > 0 per row")
    out_h = np.ones((b, j_dim, l_dim), dtype=np.float64)
    out_err = np.zeros(b, dtype=np.float64)
    if b == 0 or j_dim == 0 or l_dim == 0:
        return out_h, out_err

    if use_native and _BACKEND.available:
        _BACKEND.lib.e_audit_sinkhorn_double_norm(
            _ptr_f64(g),
            _ptr_f64(p),
            _ptr_f64(q),
            ctypes.c_int64(b),
            ctypes.c_int32(j_dim),
            ctypes.c_int32(l_dim),
            ctypes.c_int32(max_iters),
            ctypes.c_double(tol),
            _ptr_f64(out_h),
            _ptr_f64(out_err),
        )
        return out_h, out_err

    # Exact FP64 NumPy fallback with full zero-support post-convergence normalization!
    safe_iters = max(1, min(int(max_iters), 500))
    safe_tol = float(tol) if (math.isfinite(tol) and tol > 0.0) else 1e-7
    for idx in range(b):
        pv = p[idx] / float(np.sum(p[idx]))
        qv = q[idx] / float(np.sum(q[idx]))
        gs = np.minimum(g[idx], 1e12)
        p_pos = pv > 0.0
        q_pos = qv > 0.0
        u = np.ones(j_dim, dtype=np.float64)
        v = np.ones(l_dim, dtype=np.float64)
        for _ in range(safe_iters):
            denom_u = gs @ (qv * v)
            u = np.where(p_pos & (denom_u > 1e-300), 1.0 / np.maximum(denom_u, 1e-300), u)
            denom_v = (pv * u) @ gs
            v = np.where(q_pos & (denom_v > 1e-300), 1.0 / np.maximum(denom_v, 1e-300), v)
            h_cur = (u[:, None] * gs) * v[None, :]
            r_err = float(np.max(np.abs((h_cur @ qv)[p_pos] - 1.0))) if np.any(p_pos) else 0.0
            c_err = float(np.max(np.abs((pv @ h_cur)[q_pos] - 1.0))) if np.any(q_pos) else 0.0
            if max(r_err, c_err) <= safe_tol:
                break
        # Phase 2: Post-convergence zero-support row & col normalization (fixes GPT-6.3 P0.3!)
        denom_u0 = gs @ (qv * v)
        u = np.where((~p_pos) & (denom_u0 > 1e-300), 1.0 / np.maximum(denom_u0, 1e-300), u)
        denom_v0 = (pv * u) @ gs
        v = np.where((~q_pos) & (denom_v0 > 1e-300), 1.0 / np.maximum(denom_v0, 1e-300), v)
        h_fin = (u[:, None] * gs) * v[None, :]
        both_zero = (~p_pos)[:, None] & (~q_pos)[None, :]
        h_fin = np.where(both_zero, 1.0, np.maximum(0.0, np.nan_to_num(h_fin, nan=1.0)))
        out_h[idx] = h_fin
        # Phase 3: Recompute residual across EVERY row & EVERY column on returned H!
        r_all = float(np.max(np.abs((h_fin @ qv) - 1.0)))
        c_all = float(np.max(np.abs((pv @ h_fin) - 1.0)))
        out_err[idx] = max(r_all, c_all)
    return out_h, out_err


def cusum_batch(
    llr: NDArray[np.float64],
    drift: float,
    *,
    return_trajectory: bool = False,
    use_native: bool = True,
) -> tuple[NDArray[np.float64], NDArray[np.float64] | None]:
    arr = np.ascontiguousarray(llr, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D array (B, T), got shape {arr.shape}")
    b, t = arr.shape
    max_out = np.zeros(b, dtype=np.float64)
    traj_out = np.zeros((b, t), dtype=np.float64) if return_trajectory else None
    if b == 0 or t == 0:
        return max_out, traj_out

    if use_native and _BACKEND.available:
        _BACKEND.lib.e_audit_cusum_batch(
            _ptr_f64(arr),
            ctypes.c_int64(b),
            ctypes.c_int64(t),
            ctypes.c_double(drift),
            _ptr_f64(max_out),
            _ptr_f64(traj_out),
        )
        return max_out, traj_out

    safe_drift = _clamp_finite_signed(float(drift))
    for i in range(b):
        c = 0.0
        max_c = 0.0
        for step in range(t):
            x = _clamp_finite_signed(float(arr[i, step]))
            c = max(0.0, _clamp_finite_signed(c + _clamp_finite_signed(x - safe_drift)))
            if c > max_c:
                max_c = c
            if traj_out is not None:
                traj_out[i, step] = c
        max_out[i] = max_c
    return max_out, traj_out


def sparse_toggle_trajectory_batch(
    round_evalues: NDArray[np.float64],
    toggle_grid: tuple[float, ...] = (0.05, 0.1, 0.25, 0.5, 1.0),
    *,
    use_native: bool = True,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Return `(contemporaneous_log_wealth (B, R), max_log_wealth (B,), max_esr (B,))`.

    Exact zero-factor handling (bankrupted components stay dead; no supermartingale-breaking floor).
    """
    e = np.ascontiguousarray(round_evalues, dtype=np.float64)
    if e.ndim != 2:
        raise ValueError(f"Expected 2D array (B, R), got {e.shape}")
    if len(toggle_grid) == 0:
        raise ValueError("toggle_grid must be non-empty")
    b, r = e.shape
    out_traj = np.zeros((b, r), dtype=np.float64)
    out_max = np.zeros(b, dtype=np.float64)
    out_esr = np.zeros(b, dtype=np.float64)
    if b == 0 or r == 0:
        return out_traj, out_max, out_esr

    rhos = np.ascontiguousarray(toggle_grid, dtype=np.float64)
    # Uniform prior over toggle_grid matching MATHEMATICAL_MODEL.md (fixes GPT-6.3 P2 mismatch!)
    weights = np.full(len(toggle_grid), 1.0 / float(len(toggle_grid)), dtype=np.float64)
    log_w = np.ascontiguousarray(np.log(weights), dtype=np.float64)

    if use_native and _BACKEND.available:
        _BACKEND.lib.e_audit_sparse_toggle_trajectory(
            _ptr_f64(e),
            ctypes.c_int64(b),
            ctypes.c_int64(r),
            _ptr_f64(rhos),
            _ptr_f64(log_w),
            ctypes.c_int32(len(toggle_grid)),
            _ptr_f64(out_traj),
            _ptr_f64(out_max),
            _ptr_f64(out_esr),
        )
        return out_traj, out_max, out_esr

    safe_e = np.where(np.isnan(e) | (e <= 0.0), 0.0, np.minimum(e, _K_MAX_FINITE))
    for bi in range(b):
        comp_log = log_w.copy()
        dead = np.zeros(len(toggle_grid), dtype=np.bool_)
        best = 0.0
        sr = 0.0
        best_sr = 0.0
        for ri in range(r):
            er = float(safe_e[bi, ri])
            if er <= 0.0:
                sr = 0.0
            else:
                base = sr + 1.0
                sr = _K_MAX_FINITE if base > (_K_MAX_FINITE / er) else base * er
            if sr > best_sr:
                best_sr = sr
            for k, rho in enumerate(rhos.tolist()):
                if dead[k]:
                    continue
                step_e = (1.0 - rho) + rho * er
                if not (step_e > 0.0):
                    dead[k] = True
                    comp_log[k] = -math.inf
                else:
                    comp_log[k] = _clamp_finite_signed(
                        comp_log[k] + math.log(min(step_e, _K_MAX_FINITE))
                    )
            alive_vals = comp_log[~dead]
            if alive_vals.size == 0:
                cur_mix = -math.inf
            else:
                m = float(np.max(alive_vals))
                s = float(np.sum(np.exp(np.clip(alive_vals - m, -745.0, 0.0))))
                cur_mix = (m + math.log(s)) if s > 0.0 else -math.inf
            out_traj[bi, ri] = cur_mix
            if math.isfinite(cur_mix) and cur_mix > best:
                best = cur_mix
        out_max[bi] = best
        out_esr[bi] = best_sr
    return out_traj, out_max, out_esr


def csr_log_transition_step(
    indptr: NDArray[np.int32],
    indices: NDArray[np.int32],
    log_weights: NDArray[np.float64],
    log_state: NDArray[np.float64],
    *,
    use_native: bool = True,
) -> NDArray[np.float64]:
    ip = np.ascontiguousarray(indptr, dtype=np.int32)
    idx = np.ascontiguousarray(indices, dtype=np.int32)
    lw = np.ascontiguousarray(log_weights, dtype=np.float64)
    ls = np.ascontiguousarray(log_state, dtype=np.float64)
    n = int(ls.shape[0])
    if n == 0:
        return np.empty(0, dtype=np.float64)
    ip = _sanitize_offsets(ip, int(idx.shape[0]))
    out = np.full(n, _K_NEG_INF, dtype=np.float64)
    if use_native and _BACKEND.available:
        _BACKEND.lib.e_audit_csr_log_step(
            _ptr_i32(ip),
            _ptr_i32(idx),
            _ptr_f64(lw),
            _ptr_f64(ls),
            ctypes.c_int64(n),
            _ptr_f64(out),
        )
        return out
    max_e = int(ip[n])
    for i in range(n):
        s, e = int(ip[i]), int(ip[i + 1])
        if s < 0 or e <= s or e > max_e:
            continue
        nbrs = idx[s:e]
        ok = (nbrs >= 0) & (nbrs < n)
        if not np.any(ok):
            continue
        vals = ls[nbrs[ok]] + lw[s:e][ok]
        fin = vals[np.isfinite(vals) & (vals > _K_NEG_INF * 0.5)]
        if fin.size > 0:
            m = float(np.max(fin))
            out[i] = m + float(np.log(np.sum(np.exp(fin - m))))
    return out


def nav_build_transitions(
    indptr: NDArray[np.int32],
    indices: NDArray[np.int32],
    edge_dists: NDArray[np.float32],
    *,
    stay_prob: float = 0.35,
    step_scale_units: float = 180.0,
    use_native: bool = True,
) -> tuple[NDArray[np.float64], NDArray[np.int32], NDArray[np.int32], NDArray[np.float64]]:
    """Build column-stochastic transitions with TRUE `stay_prob` self-loop probability."""
    ip = np.ascontiguousarray(indptr, dtype=np.int32)
    idx = np.ascontiguousarray(indices, dtype=np.int32)
    dists = np.ascontiguousarray(edge_dists, dtype=np.float32)
    v = int(ip.shape[0]) - 1
    e = int(idx.shape[0])
    if v <= 0 or e == 0:
        return (
            np.empty(0, dtype=np.float64),
            np.zeros(max(v, 0) + 1, dtype=np.int32),
            np.empty(0, dtype=np.int32),
            np.empty(0, dtype=np.float64),
        )
    ip = _sanitize_offsets(ip, e)
    fwd_lw = np.full(e, _K_NEG_INF, dtype=np.float64)
    bwd_ip = np.zeros(v + 1, dtype=np.int32)
    bwd_idx = np.zeros(e, dtype=np.int32)
    bwd_lw = np.full(e, _K_NEG_INF, dtype=np.float64)

    if use_native and _BACKEND.available:
        _BACKEND.lib.e_audit_nav_build_transitions(
            _ptr_i32(ip),
            _ptr_i32(idx),
            _ptr_f32(dists),
            ctypes.c_int64(v),
            ctypes.c_int64(e),
            ctypes.c_double(stay_prob),
            ctypes.c_double(step_scale_units),
            _ptr_f64(fwd_lw),
            _ptr_i32(bwd_ip),
            _ptr_i32(bwd_idx),
            _ptr_f64(bwd_lw),
        )
        return fwd_lw, bwd_ip, bwd_idx, bwd_lw

    safe_stay = min(1.0, max(0.0, float(stay_prob))) if math.isfinite(stay_prob) else 0.35
    safe_scale = (
        float(step_scale_units)
        if (math.isfinite(step_scale_units) and step_scale_units > 1e-12)
        else 1e-12
    )
    move_raw = np.zeros(e, dtype=np.float64)
    is_self = np.zeros(e, dtype=np.bool_)
    edge_valid = np.zeros(e, dtype=np.bool_)
    move_sum = np.zeros(v, dtype=np.float64)
    self_count = np.zeros(v, dtype=np.int32)
    counts = np.zeros(v, dtype=np.int32)
    for i in range(v):
        s, end = int(ip[i]), int(ip[i + 1])
        for k in range(s, end):
            j = int(idx[k])
            if not (0 <= j < v) or edge_valid[k]:
                continue
            edge_valid[k] = True
            counts[j] += 1
            if j == i:
                is_self[k] = True
                self_count[j] += 1
            else:
                dk = max(0.0, float(dists[k])) if math.isfinite(float(dists[k])) else 0.0
                w = max(math.exp(-dk / safe_scale), 1e-300)
                move_raw[k] = w
                move_sum[j] += w
    for k in range(e):
        if not edge_valid[k]:
            continue
        j = int(idx[k])
        ms = float(move_sum[j])
        sc = int(self_count[j])
        if is_self[k]:
            prob = (safe_stay if ms > 0.0 else 1.0) / float(max(1, sc))
        else:
            budget = (1.0 - safe_stay) if sc > 0 else 1.0
            prob = budget * (move_raw[k] / ms) if ms > 0.0 else 0.0
        fwd_lw[k] = math.log(prob) if prob > 0.0 else _K_NEG_INF
    np.cumsum(counts, out=bwd_ip[1:])
    cursor = bwd_ip[:-1].copy()
    placed = np.zeros(e, dtype=np.bool_)
    for i in range(v):
        s, end = int(ip[i]), int(ip[i + 1])
        for k in range(s, end):
            if not edge_valid[k] or placed[k]:
                continue
            j = int(idx[k])
            pos = int(cursor[j])
            cursor[j] += 1
            bwd_idx[pos] = i
            bwd_lw[pos] = fwd_lw[k]
            placed[k] = True
    return fwd_lw, bwd_ip, bwd_idx, bwd_lw


def nearest_nodes_batch(
    queries_xyz: NDArray[np.float32],
    node_coords: NDArray[np.float32],
    *,
    use_native: bool = True,
) -> NDArray[np.int32]:
    q = np.ascontiguousarray(queries_xyz, dtype=np.float32)
    nodes = np.ascontiguousarray(node_coords, dtype=np.float32)
    orig_shape = q.shape[:-1]
    flat_q = q.reshape(-1, 3)
    n_q = int(flat_q.shape[0])
    n_v = int(nodes.shape[0])
    out = np.zeros(n_q, dtype=np.int32)
    if n_q == 0 or n_v == 0:
        return out.reshape(orig_shape)
    if use_native and _BACKEND.available:
        _BACKEND.lib.e_audit_nearest_nodes(
            _ptr_f32(flat_q),
            ctypes.c_int64(n_q),
            _ptr_f32(nodes),
            ctypes.c_int64(n_v),
            _ptr_i32(out),
        )
        return out.reshape(orig_shape)
    # Chunked NumPy fallback (avoids huge O(Q*V) memory blowups)
    node_ok = np.all(np.isfinite(nodes), axis=-1)
    for start in range(0, n_q, 256):
        end = min(n_q, start + 256)
        chunk = flat_q[start:end].astype(np.float64)
        q_ok = np.all(np.isfinite(chunk), axis=-1)
        diff = chunk[:, None, :] - nodes[None, :, :].astype(np.float64)
        d2 = np.sum(diff * diff, axis=-1)
        d2 = np.where(node_ok[None, :] & np.isfinite(d2), d2, np.inf)
        best = np.argmin(d2, axis=-1).astype(np.int32)
        out[start:end] = np.where(q_ok, best, 0)
    return out.reshape(orig_shape)


def sb_rabiner_sample_round_native(
    fwd_indptr: NDArray[np.int32],
    fwd_indices: NDArray[np.int32],
    fwd_w: NDArray[np.float64],
    bwd_indptr: NDArray[np.int32] | None,
    bwd_indices: NDArray[np.int32] | None,
    bwd_w: NDArray[np.float64] | None,
    potentials: NDArray[np.float64],
    *,
    pin_nodes_arr: NDArray[np.int32] | None = None,
    prior_prob: NDArray[np.float64] | None = None,
    num_samples: int = 64,
    seed: int = 42,
    return_gamma: bool = False,
    use_native: bool = True,
) -> tuple[NDArray[np.int32], NDArray[np.float64] | None, float, bool] | None:
    """Exact Rabiner FFBS reference solver (independent counter RNG, skips beta unless requested).

    Returns `(node_trajs (M, T), gamma_opt (T, V) | None, log_z, inconsistent)` or None if no DLL.
    """
    if not (use_native and _BACKEND.available):
        return None
    pot = np.ascontiguousarray(potentials, dtype=np.float64)
    steps, v = int(pot.shape[0]), int(pot.shape[1])
    if steps <= 0 or v <= 0:
        return (
            np.empty((max(0, num_samples), max(0, steps)), dtype=np.int32),
            np.empty((max(0, steps), max(0, v)), dtype=np.float64) if return_gamma else None,
            0.0,
            False,
        )
    f_ip = _sanitize_offsets(
        np.ascontiguousarray(fwd_indptr, dtype=np.int32), int(fwd_indices.shape[0])
    )
    f_idx = np.ascontiguousarray(fwd_indices, dtype=np.int32)
    f_w = np.ascontiguousarray(fwd_w, dtype=np.float64)
    b_ip = (
        _sanitize_offsets(
            np.ascontiguousarray(bwd_indptr, dtype=np.int32), int(bwd_indices.shape[0])
        )
        if (bwd_indptr is not None and bwd_indices is not None)
        else None
    )
    b_idx = np.ascontiguousarray(bwd_indices, dtype=np.int32) if bwd_indices is not None else None
    b_w = np.ascontiguousarray(bwd_w, dtype=np.float64) if bwd_w is not None else None
    pins = (
        np.ascontiguousarray(pin_nodes_arr, dtype=np.int32) if pin_nodes_arr is not None else None
    )
    prior = np.ascontiguousarray(prior_prob, dtype=np.float64) if prior_prob is not None else None

    m_cnt = max(0, int(num_samples))
    out_trajs = np.zeros((m_cnt, steps), dtype=np.int32)
    out_gamma = np.zeros((steps, v), dtype=np.float64) if return_gamma else None
    out_log_z = np.zeros(1, dtype=np.float64)
    out_inc = np.zeros(1, dtype=np.int32)

    _BACKEND.lib.e_audit_sb_rabiner_sample_round(
        _ptr_i32(f_ip),
        _ptr_i32(f_idx),
        _ptr_f64(f_w),
        _ptr_i32(b_ip),
        _ptr_i32(b_idx),
        _ptr_f64(b_w),
        _ptr_f64(pot),
        _ptr_i32(pins),
        _ptr_f64(prior),
        ctypes.c_int64(steps),
        ctypes.c_int64(v),
        ctypes.c_int64(m_cnt),
        ctypes.c_uint64(int(seed) & 0xFFFFFFFFFFFFFFFF),
        _ptr_i32(out_trajs),
        _ptr_f64(out_gamma),
        _ptr_f64(out_log_z),
        _ptr_i32(out_inc),
    )
    return out_trajs, out_gamma, float(out_log_z[0]), bool(out_inc[0] != 0)


def pmbm_exact5_batch(
    log_lik_batch: NDArray[np.float64],
    *,
    use_native: bool = True,
) -> NDArray[np.float64] | None:
    if not (use_native and _BACKEND.available):
        return None
    ll = np.ascontiguousarray(log_lik_batch, dtype=np.float64)
    if ll.ndim != 3 or ll.shape[1] != ll.shape[2] or not (1 <= ll.shape[1] <= 5):
        raise ValueError(f"Expected (B, N, N) with 1 <= N <= 5, got {ll.shape}")
    b, n, _ = ll.shape
    out = np.zeros((b, n, n), dtype=np.float64)
    if b == 0:
        return out
    _BACKEND.lib.e_audit_pmbm_exact5(
        _ptr_f64(ll), ctypes.c_int64(b), ctypes.c_int32(n), _ptr_f64(out)
    )
    return out


def team_potentials_pvs_round_native(
    node_coords: NDArray[np.float32],
    team_nodes: NDArray[np.int32],
    team_pos: NDArray[np.float32],
    team_yaws_deg: NDArray[np.float32],
    team_pitches_deg: NDArray[np.float32],
    team_duck: NDArray[np.float32],
    team_alive: NDArray[np.bool_],
    team_flash_blind: NDArray[np.float32],
    smoke_xyz: NDArray[np.float32],
    smoke_offsets: NDArray[np.int32],
    sound_xyz: NDArray[np.float32],
    sound_half_ranges: NDArray[np.float32],
    sound_offsets: NDArray[np.int32],
    *,
    pvs_any_bits: NDArray[np.uint64] | None = None,
    pvs_frac_u8: NDArray[np.uint8] | None = None,
    he_xyz: NDArray[np.float32] | None = None,
    he_offsets: NDArray[np.int32] | None = None,
    sound_nodes: NDArray[np.int32] | None = None,
    smoke_radius: float = 144.0,
    he_hole_radius: float = 120.0,
    wall_audio_atten: float = 1.6,
    los_killing_potential: float = 6.0,
    acoustic_sigma: float = 220.0,
    half_hfov_deg: float = 53.13,
    half_vfov_deg: float = 37.0,
    eye_height_standing: float = 63.97,
    use_native: bool = True,
) -> NDArray[np.float64] | None:
    if not (use_native and _BACKEND.available):
        return None
    nc = np.ascontiguousarray(node_coords, dtype=np.float32)
    tn = np.ascontiguousarray(team_nodes, dtype=np.int32)
    tp = np.ascontiguousarray(team_pos, dtype=np.float32)
    ty = np.ascontiguousarray(team_yaws_deg, dtype=np.float32)
    tpi = np.ascontiguousarray(team_pitches_deg, dtype=np.float32)
    td = np.ascontiguousarray(team_duck, dtype=np.float32)
    ta = np.ascontiguousarray(team_alive, dtype=np.uint8)
    tf = np.ascontiguousarray(team_flash_blind, dtype=np.float32)
    steps, k_team = int(tp.shape[0]), int(tp.shape[1])
    v = int(nc.shape[0])
    out = np.zeros((steps, v), dtype=np.float64)
    if steps == 0 or v == 0:
        return out

    pvs_b = (
        np.ascontiguousarray(pvs_any_bits, dtype=np.uint64) if pvs_any_bits is not None else None
    )
    pvs_f = np.ascontiguousarray(pvs_frac_u8, dtype=np.uint8) if pvs_frac_u8 is not None else None
    pvs_words = int(pvs_b.shape[1]) if (pvs_b is not None and pvs_b.ndim == 2) else 0
    sm_xyz = np.ascontiguousarray(smoke_xyz, dtype=np.float32)
    sm_off = _sanitize_offsets(
        np.ascontiguousarray(smoke_offsets, dtype=np.int32), int(sm_xyz.shape[0])
    )
    h_xyz = (
        np.ascontiguousarray(he_xyz, dtype=np.float32)
        if he_xyz is not None
        else np.zeros((0, 3), dtype=np.float32)
    )
    h_off = (
        _sanitize_offsets(np.ascontiguousarray(he_offsets, dtype=np.int32), int(h_xyz.shape[0]))
        if he_offsets is not None
        else np.zeros(steps + 1, dtype=np.int32)
    )
    sn_xyz = np.ascontiguousarray(sound_xyz, dtype=np.float32)
    sn_hr = np.ascontiguousarray(sound_half_ranges, dtype=np.float32)
    sn_off = _sanitize_offsets(
        np.ascontiguousarray(sound_offsets, dtype=np.int32), int(sn_xyz.shape[0])
    )
    sn_nodes = (
        np.ascontiguousarray(sound_nodes, dtype=np.int32) if sound_nodes is not None else None
    )

    _BACKEND.lib.e_audit_team_potentials_pvs_round(
        _ptr_f32(nc),
        ctypes.c_int64(v),
        _ptr_u64(pvs_b),
        _ptr_u8(pvs_f),
        ctypes.c_int32(pvs_words),
        _ptr_i32(tn),
        _ptr_f32(tp),
        _ptr_f32(ty),
        _ptr_f32(tpi),
        _ptr_f32(td),
        _ptr_u8(ta),
        _ptr_f32(tf),
        ctypes.c_int64(steps),
        ctypes.c_int32(k_team),
        _ptr_f32(sm_xyz),
        _ptr_i32(sm_off),
        _ptr_f32(h_xyz),
        _ptr_i32(h_off),
        _ptr_f32(sn_xyz),
        _ptr_f32(sn_hr),
        _ptr_i32(sn_nodes),
        _ptr_i32(sn_off),
        ctypes.c_double(smoke_radius),
        ctypes.c_double(he_hole_radius),
        ctypes.c_double(wall_audio_atten),
        ctypes.c_double(los_killing_potential),
        ctypes.c_double(acoustic_sigma),
        ctypes.c_double(half_hfov_deg),
        ctypes.c_double(half_vfov_deg),
        ctypes.c_double(eye_height_standing),
        _ptr_f64(out),
    )
    return out


def nav_apsp_native(
    out_indptr: NDArray[np.int32],
    out_indices: NDArray[np.int32],
    out_dists: NDArray[np.float32],
    *,
    return_next_hop: bool = False,
    use_native: bool = True,
) -> tuple[NDArray[np.float32], NDArray[np.int32] | None]:
    """Compute All-Pairs Geodesic Shortest-Path Matrix (fixed float64 queue parity in Python!)."""
    ip = np.ascontiguousarray(out_indptr, dtype=np.int32)
    idx = np.ascontiguousarray(out_indices, dtype=np.int32)
    d = np.ascontiguousarray(out_dists, dtype=np.float32)
    v = int(ip.shape[0]) - 1
    if v <= 0:
        return np.zeros((0, 0), dtype=np.float32), (
            np.zeros((0, 0), dtype=np.int32) if return_next_hop else None
        )
    ip = _sanitize_offsets(ip, int(idx.shape[0]))
    dist_mat = np.full((v, v), np.inf, dtype=np.float32)
    hop_mat = (
        np.broadcast_to(np.arange(v, dtype=np.int32)[:, None], (v, v)).copy()
        if return_next_hop
        else None
    )
    if use_native and _BACKEND.available:
        _BACKEND.lib.e_audit_nav_apsp(
            _ptr_i32(ip),
            _ptr_i32(idx),
            _ptr_f32(d),
            ctypes.c_int64(v),
            _ptr_f32(dist_mat),
            _ptr_i32(hop_mat),
        )
        return dist_mat, hop_mat

    # Fixed Python fallback: accumulate in float64 consistently (fixes float32 truncation bug!)
    max_e = int(ip[v])
    for src in range(v):
        dist64 = np.full(v, math.inf, dtype=np.float64)
        dist64[src] = 0.0
        pq: list[tuple[float, int]] = [(0.0, src)]
        while pq:
            cur_d, u = heapq.heappop(pq)
            if cur_d > dist64[u]:
                continue
            s, e = int(ip[u]), int(ip[u + 1])
            if s < 0 or e <= s or e > max_e:
                continue
            for k in range(s, e):
                nxt = int(idx[k])
                if nxt < 0 or nxt >= v or nxt == u:
                    continue
                w = float(d[k])
                if not math.isfinite(w) or w < 0.0:
                    continue
                nd = cur_d + w
                if nd < dist64[nxt]:
                    dist64[nxt] = nd
                    if hop_mat is not None:
                        hop_mat[src, nxt] = nxt if u == src else hop_mat[src, u]
                    heapq.heappush(pq, (nd, nxt))
        dist_mat[src] = dist64.astype(np.float32)
    return dist_mat, hop_mat


def occluded_align_scores_native(
    player_pos: NDArray[np.float32],
    player_yaw_deg: NDArray[np.float32],
    player_pitch_deg: NDArray[np.float32],
    enemy_trajs: NDArray[np.float32],
    occluded_mask: NDArray[np.bool_],
    *,
    sharpness_deg: float = 12.0,
    use_native: bool = True,
) -> NDArray[np.float64] | None:
    if not (use_native and _BACKEND.available):
        return None
    pp = np.ascontiguousarray(player_pos, dtype=np.float32)
    py = np.ascontiguousarray(player_yaw_deg, dtype=np.float32)
    ppi = np.ascontiguousarray(player_pitch_deg, dtype=np.float32)
    et = np.ascontiguousarray(enemy_trajs, dtype=np.float32)
    occ = np.ascontiguousarray(occluded_mask, dtype=np.uint8)
    k_cand, steps = int(et.shape[0]), int(et.shape[1])
    out = np.zeros(k_cand, dtype=np.float64)
    if k_cand == 0 or steps == 0:
        return out
    _BACKEND.lib.e_audit_occluded_align_scores(
        _ptr_f32(pp),
        _ptr_f32(py),
        _ptr_f32(ppi),
        _ptr_f32(et),
        _ptr_u8(occ),
        ctypes.c_int64(k_cand),
        ctypes.c_int64(steps),
        ctypes.c_double(sharpness_deg),
        _ptr_f64(out),
    )
    return out


def kinetic_ctmc_step_native(
    indptr: NDArray[np.int32],
    indices: NDArray[np.int32],
    p_weights: NDArray[np.float64],
    state_in: NDArray[np.float64],
    *,
    gamma_dt: float,
    order_p: int = 8,
    use_native: bool = True,
) -> NDArray[np.float64]:
    ip = np.ascontiguousarray(indptr, dtype=np.int32)
    idx = np.ascontiguousarray(indices, dtype=np.int32)
    pw = np.ascontiguousarray(p_weights, dtype=np.float64)
    st = np.ascontiguousarray(state_in, dtype=np.float64)
    n = int(st.shape[0])
    out = np.zeros(n, dtype=np.float64)
    if n == 0:
        return out
    ip = _sanitize_offsets(ip, int(idx.shape[0]))
    if use_native and _BACKEND.available:
        _BACKEND.lib.e_audit_kinetic_ctmc_step(
            _ptr_i32(ip),
            _ptr_i32(idx),
            _ptr_f64(pw),
            _ptr_f64(st),
            ctypes.c_int64(n),
            ctypes.c_double(gamma_dt),
            ctypes.c_int32(order_p),
            _ptr_f64(out),
        )
        return out

    cur = np.maximum(np.nan_to_num(st, nan=0.0, posinf=0.0, neginf=0.0), 0.0)
    s_in = float(cur.sum())
    cur = (cur / s_in) if s_in > 1e-300 else np.full(n, 1.0 / n, dtype=np.float64)
    safe_p = max(0, min(int(order_p), 4096)) if gamma_dt > 0.0 else 0
    if safe_p == 0:
        return cur
    log_gdt = math.log(gamma_dt)
    log_c = np.array(
        [k * log_gdt - math.lgamma(k + 1.0) for k in range(safe_p + 1)], dtype=np.float64
    )
    coeffs = np.exp(np.clip(log_c - float(np.max(log_c)), -745.0, 0.0))
    out = coeffs[0] * cur
    max_e = int(ip[n])
    for k in range(1, safe_p + 1):
        nxt = np.zeros(n, dtype=np.float64)
        for i in range(n):
            s, e = int(ip[i]), int(ip[i + 1])
            if 0 <= s < e <= max_e:
                nbrs = idx[s:e]
                ok = (nbrs >= 0) & (nbrs < n)
                if np.any(ok):
                    nxt[i] = float(np.sum(cur[nbrs[ok]] * np.maximum(pw[s:e][ok], 0.0)))
        out += coeffs[k] * nxt
        cur = nxt
    tot = float(out.sum())
    return (out / tot) if tot > 1e-300 else np.full(n, 1.0 / n, dtype=np.float64)
