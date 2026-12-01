"""Zero-dependency ctypes bindings for E-AUDIT C++20 + OpenMP kernels with NumPy fallbacks."""

from __future__ import annotations

import contextlib
import ctypes
import math
import os
import platform
import shutil
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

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
    """Clamp CSR/packed offsets into [0, max_len] only when out-of-bounds values exist."""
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

                lib.e_audit_cusum_batch.argtypes = [
                    p_f64, ctypes.c_int64, ctypes.c_int64, ctypes.c_double, p_f64, p_f64,
                ]
                lib.e_audit_cusum_batch.restype = None

                lib.e_audit_eprocess_batch.argtypes = [
                    p_f64, ctypes.c_int64, ctypes.c_int64,
                    ctypes.c_double, ctypes.c_double, ctypes.c_double, p_f64,
                ]
                lib.e_audit_eprocess_batch.restype = None

                lib.e_audit_mixture_and_esr.argtypes = [
                    p_f64, ctypes.c_int64, ctypes.c_int64,
                    p_f64, p_f64, ctypes.c_int32, p_f64, p_f64,
                ]
                lib.e_audit_mixture_and_esr.restype = None

                lib.e_audit_csr_log_step.argtypes = [
                    p_i32, p_i32, p_f64, p_f64, ctypes.c_int64, p_f64,
                ]
                lib.e_audit_csr_log_step.restype = None

                lib.e_audit_nav_build_transitions.argtypes = [
                    p_i32, p_i32, p_f32, ctypes.c_int64, ctypes.c_int64,
                    ctypes.c_double, ctypes.c_double, p_f64, p_i32, p_i32, p_f64,
                ]
                lib.e_audit_nav_build_transitions.restype = None

                lib.e_audit_nearest_nodes.argtypes = [
                    p_f32, ctypes.c_int64, p_f32, ctypes.c_int64, p_i32,
                ]
                lib.e_audit_nearest_nodes.restype = None

                lib.e_audit_team_potentials_round.argtypes = [
                    p_f32, ctypes.c_int64,
                    p_f32, p_f32, p_u8, p_f32, ctypes.c_int64, ctypes.c_int32,
                    p_f32, p_i32, p_f32, p_f32, p_i32,
                    ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
                    p_f64,
                ]
                lib.e_audit_team_potentials_round.restype = None

                lib.e_audit_sb_sample_round.argtypes = [
                    p_i32, p_i32, p_f64, p_i32, p_i32, p_f64,
                    p_f64, p_i32, p_f64,
                    ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_uint64,
                    p_i32, p_f64,
                ]
                lib.e_audit_sb_sample_round.restype = None

                lib.e_audit_occluded_align_scores.argtypes = [
                    p_f32, p_f32, p_f32, p_f32, p_u8,
                    ctypes.c_int64, ctypes.c_int64, ctypes.c_double, p_f64,
                ]
                lib.e_audit_occluded_align_scores.restype = None

                lib.e_audit_mu_law_quantize.argtypes = [
                    p_f32, ctypes.c_int64, ctypes.c_float, ctypes.c_float, ctypes.c_int32, p_i32,
                ]
                lib.e_audit_mu_law_quantize.restype = None

                lib.e_audit_sb_rabiner_sample_round.argtypes = [
                    p_i32, p_i32, p_f64, p_i32, p_i32, p_f64,
                    p_f64, p_i32, p_f64,
                    ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int32,
                    ctypes.c_uint64, p_i32, p_f64, p_f64,
                ]
                lib.e_audit_sb_rabiner_sample_round.restype = None

                lib.e_audit_pmbm_exact5.argtypes = [
                    p_f64, ctypes.c_int64, ctypes.c_int32, p_f64,
                ]
                lib.e_audit_pmbm_exact5.restype = None

                lib.e_audit_team_potentials_pvs_round.argtypes = [
                    p_f32, ctypes.c_int64,
                    p_u64, p_u8, ctypes.c_int32,
                    p_i32, p_f32, p_f32, p_f32, p_f32, p_u8, p_f32,
                    ctypes.c_int64, ctypes.c_int32,
                    p_f32, p_i32, p_f32, p_i32,
                    p_f32, p_f32, p_i32, p_i32,
                    ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
                    ctypes.c_double, ctypes.c_double, ctypes.c_double,
                    p_f64,
                ]
                lib.e_audit_team_potentials_pvs_round.restype = None

                lib.e_audit_nav_apsp.argtypes = [
                    p_i32, p_i32, p_f32, ctypes.c_int64, p_f32, p_i32,
                ]
                lib.e_audit_nav_apsp.restype = None

                lib.e_audit_kinetic_ctmc_step.argtypes = [
                    p_i32, p_i32, p_f64, p_f64,
                    ctypes.c_int64, ctypes.c_double, ctypes.c_int32, p_f64,
                ]
                lib.e_audit_kinetic_ctmc_step.restype = None

                lib.e_audit_dma_multimodal_scores.argtypes = [
                    p_f32, p_i32, p_f32, p_f32, p_f32, p_f32,
                    p_f32, p_f32, ctypes.c_int64,
                    p_f32, p_i32, p_u8,
                    ctypes.c_int64, ctypes.c_int64,
                    ctypes.c_double, ctypes.c_double, p_f64,
                ]
                lib.e_audit_dma_multimodal_scores.restype = None
                self._lib = lib
            except (OSError, AttributeError):
                self._lib = None

    @property
    def available(self) -> bool:
        return self._lib is not None

    @property
    def lib(self) -> ctypes.CDLL:
        assert self._lib is not None
        return self._lib


_BACKEND = _NativeBackend()


def native_available() -> bool:
    """Return True if the compiled C++20 + OpenMP library is loaded."""
    return _BACKEND.available


def cusum_batch(
    llr: NDArray[np.float64],
    drift: float,
    *,
    return_trajectory: bool = False,
    use_native: bool = True,
) -> tuple[NDArray[np.float64], NDArray[np.float64] | None]:
    """Compute Page's CUSUM max statistic (and optional trajectories) over shape (B, T)."""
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
            diff = _clamp_finite_signed(x - safe_drift)
            next_c = _clamp_finite_signed(c + diff)
            c = next_c if next_c > 0.0 else 0.0
            if c > max_c:
                max_c = c
            if traj_out is not None:
                traj_out[i, step] = c
        max_out[i] = max_c
    return max_out, traj_out


def eprocess_max_log_wealth(
    llr: NDArray[np.float64],
    *,
    eta: float = 0.8,
    gamma: float = 1.0,
    psi: float = 0.0,
    use_native: bool = True,
) -> NDArray[np.float64]:
    """Compute running maximum log-wealth of a calibrated Ville e-process over shape (B, T)."""
    arr = np.ascontiguousarray(llr, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D array (B, T), got shape {arr.shape}")
    b, t = arr.shape
    out = np.zeros(b, dtype=np.float64)
    if b == 0 or t == 0:
        return out

    if use_native and _BACKEND.available:
        _BACKEND.lib.e_audit_eprocess_batch(
            _ptr_f64(arr),
            ctypes.c_int64(b),
            ctypes.c_int64(t),
            ctypes.c_double(eta),
            ctypes.c_double(gamma),
            ctypes.c_double(psi),
            _ptr_f64(out),
        )
        return out

    safe_eta = _clamp_finite_signed(float(eta), 1e12)
    safe_gamma = _clamp_finite_signed(float(gamma), 1e12)
    safe_psi = _clamp_finite_signed(float(psi), 1e12)
    with np.errstate(over="ignore", invalid="ignore"):
        nan_mask = np.isnan(arr)
        raw_exp = safe_gamma * arr - safe_psi
        exponents = np.where(np.isnan(raw_exp), 0.0, np.clip(raw_exp, -20.0, 20.0))
        raw_e = 1.0 + safe_eta * (np.exp(exponents) - 1.0)
        e_vals = np.where(
            nan_mask,
            1.0,
            np.where(
                np.isfinite(raw_e),
                np.clip(raw_e, 1e-12, _K_MAX_FINITE),
                np.where(raw_e > 0.0, _K_MAX_FINITE, 1e-12),
            ),
        )
        cum_log = np.cumsum(np.log(e_vals), axis=1)
        cum_log = np.clip(cum_log, -_K_MAX_FINITE, _K_MAX_FINITE)
    return np.asarray(np.maximum(0.0, np.max(cum_log, axis=1)), dtype=np.float64)


def mixture_and_esr_batch(
    round_evalues: NDArray[np.float64],
    toggle_grid: tuple[float, ...] = (0.05, 0.1, 0.25, 0.5, 1.0),
    *,
    use_native: bool = True,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Compute Sparse-Toggle Mixture max log-wealth AND e-Shiryaev-Roberts max in one pass."""
    e = np.ascontiguousarray(round_evalues, dtype=np.float64)
    if e.ndim != 2:
        raise ValueError(f"Expected 2D array (B, R), got {e.shape}")
    if len(toggle_grid) == 0:
        raise ValueError("toggle_grid must be non-empty")
    b, r = e.shape
    out_mix = np.zeros(b, dtype=np.float64)
    out_esr = np.zeros(b, dtype=np.float64)
    if b == 0 or r == 0:
        return out_mix, out_esr

    rhos = np.ascontiguousarray(toggle_grid, dtype=np.float64)
    weights = np.array([1.0 / ((k + 1) ** 2) for k in range(len(toggle_grid))], dtype=np.float64)
    weights /= weights.sum()
    log_w = np.ascontiguousarray(np.log(weights), dtype=np.float64)

    if use_native and _BACKEND.available:
        _BACKEND.lib.e_audit_mixture_and_esr(
            _ptr_f64(e),
            ctypes.c_int64(b),
            ctypes.c_int64(r),
            _ptr_f64(rhos),
            _ptr_f64(log_w),
            ctypes.c_int32(len(toggle_grid)),
            _ptr_f64(out_mix),
            _ptr_f64(out_esr),
        )
        return out_mix, out_esr

    safe_e = np.where(np.isnan(e) | (e <= 0.0), 0.0, np.minimum(e, _K_MAX_FINITE))
    log_terms = np.empty((len(toggle_grid), b, r), dtype=np.float64)
    with np.errstate(over="ignore", invalid="ignore"):
        for k, raw_rho in enumerate(toggle_grid):
            rho = min(1.0, max(0.0, float(raw_rho))) if math.isfinite(raw_rho) else 0.0
            raw_step = (1.0 - rho) + rho * safe_e
            step_e = np.where(
                np.isfinite(raw_step),
                np.clip(raw_step, 1e-12, _K_MAX_FINITE),
                _K_MAX_FINITE,
            )
            log_terms[k] = float(log_w[k]) + np.cumsum(np.log(step_e), axis=1)
        m_max = np.max(log_terms, axis=0)
        mix_lw = m_max + np.log(np.sum(np.exp(log_terms - m_max[None, :, :]), axis=0))
    out_mix = np.asarray(
        np.maximum(0.0, np.max(np.where(np.isfinite(mix_lw), mix_lw, 0.0), axis=1)),
        dtype=np.float64,
    )

    curr = np.zeros(b, dtype=np.float64)
    max_sr = np.zeros(b, dtype=np.float64)
    for step in range(r):
        er = safe_e[:, step]
        base = curr + 1.0
        with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
            overflow = (er > 0.0) & (base > (_K_MAX_FINITE / np.where(er > 0.0, er, 1.0)))
            curr = np.where(er <= 0.0, 0.0, np.where(overflow, _K_MAX_FINITE, base * er))
        max_sr = np.maximum(max_sr, curr)
    return out_mix, max_sr


def csr_log_transition_step(
    indptr: NDArray[np.int32],
    indices: NDArray[np.int32],
    log_weights: NDArray[np.float64],
    log_state: NDArray[np.float64],
    *,
    use_native: bool = True,
) -> NDArray[np.float64]:
    """Exact log-domain sparse CSR propagation on a CS2 NavMesh graph (Neumann boundaries)."""
    ip = np.ascontiguousarray(indptr, dtype=np.int32)
    idx = np.ascontiguousarray(indices, dtype=np.int32)
    lw = np.ascontiguousarray(log_weights, dtype=np.float64)
    ls = np.ascontiguousarray(log_state, dtype=np.float64)
    if ip.ndim != 1 or idx.ndim != 1 or lw.ndim != 1 or ls.ndim != 1:
        raise ValueError("Expected 1D CSR arrays and 1D log_state")
    n = int(ls.shape[0])
    if ip.shape[0] != n + 1:
        raise ValueError(f"indptr length {ip.shape[0]} != num_nodes + 1 ({n + 1})")
    if idx.shape[0] != lw.shape[0]:
        raise ValueError(f"indices length {idx.shape[0]} != log_weights length {lw.shape[0]}")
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
    if max_e <= 0:
        return out
    for i in range(n):
        s, e = int(ip[i]), int(ip[i + 1])
        if s < 0 or e <= s or s >= max_e or e > max_e:
            out[i] = _K_NEG_INF
            continue
        nbrs = idx[s:e]
        valid_mask = (nbrs >= 0) & (nbrs < n)
        if not np.any(valid_mask):
            out[i] = _K_NEG_INF
            continue
        with np.errstate(over="ignore", invalid="ignore"):
            vals = ls[nbrs[valid_mask]] + lw[s:e][valid_mask]
            finite_vals = vals[np.isfinite(vals) & (vals > _K_NEG_INF * 0.5)]
            if finite_vals.size == 0:
                out[i] = _K_NEG_INF
                continue
            m = float(np.max(finite_vals))
            sum_exp = float(np.sum(np.exp(finite_vals - m)))
        out[i] = (
            m + math.log(sum_exp)
            if (sum_exp > 0.0 and math.isfinite(sum_exp))
            else _K_NEG_INF
        )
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
    """Build column-stochastic forward log-weights + backward transpose CSR in C++20."""
    ip = np.ascontiguousarray(indptr, dtype=np.int32)
    idx = np.ascontiguousarray(indices, dtype=np.int32)
    dists = np.ascontiguousarray(edge_dists, dtype=np.float32)
    if ip.ndim != 1 or ip.shape[0] < 1 or idx.ndim != 1 or dists.ndim != 1:
        raise ValueError("Expected 1D CSR arrays with len(indptr) >= 1")
    if idx.shape[0] != dists.shape[0]:
        raise ValueError(f"indices length {idx.shape[0]} != edge_dists length {dists.shape[0]}")

    v = int(ip.shape[0] - 1)
    e_cnt = int(idx.shape[0])
    fwd_lw = np.full(e_cnt, _K_NEG_INF, dtype=np.float64)
    bwd_ip = np.zeros(v + 1, dtype=np.int32)
    bwd_idx = np.zeros(e_cnt, dtype=np.int32)
    bwd_lw = np.full(e_cnt, _K_NEG_INF, dtype=np.float64)
    if v == 0 or e_cnt == 0:
        return fwd_lw, bwd_ip, bwd_idx, bwd_lw

    ip = _sanitize_offsets(ip, e_cnt)

    if use_native and _BACKEND.available:
        _BACKEND.lib.e_audit_nav_build_transitions(
            _ptr_i32(ip),
            _ptr_i32(idx),
            _ptr_f32(dists),
            ctypes.c_int64(v),
            ctypes.c_int64(e_cnt),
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
    raw_w = np.zeros(e_cnt, dtype=np.float64)
    edge_valid = np.zeros(e_cnt, dtype=np.bool_)
    out_sum = np.zeros(v, dtype=np.float64)
    counts = np.zeros(v, dtype=np.int32)
    counted_total = 0
    for i in range(v):
        s, e = int(ip[i]), int(ip[i + 1])
        if s < 0 or e <= s or s >= e_cnt or e > e_cnt:
            continue
        for k in range(s, e):
            if edge_valid[k] or counted_total >= e_cnt:
                continue
            j = int(idx[k])
            if j < 0 or j >= v:
                continue
            dk_raw = float(dists[k])
            dk = max(0.0, dk_raw) if math.isfinite(dk_raw) else 0.0
            w = safe_stay if j == i else (1.0 - safe_stay) * math.exp(-dk / safe_scale)
            safe_w = max(w, 1e-12) if math.isfinite(w) else 1e-12
            raw_w[k] = safe_w
            edge_valid[k] = True
            out_sum[j] += safe_w
            counts[j] += 1
            counted_total += 1
    for k in range(e_cnt):
        if edge_valid[k]:
            fwd_lw[k] = math.log(raw_w[k] / max(float(out_sum[int(idx[k])]), 1e-12))
    bwd_ip[0] = 0
    np.cumsum(counts, out=bwd_ip[1:])
    cursor = bwd_ip[:-1].copy()
    edge_placed = np.zeros(e_cnt, dtype=np.bool_)
    for i in range(v):
        s, e = int(ip[i]), int(ip[i + 1])
        if s < 0 or e <= s or s >= e_cnt or e > e_cnt:
            continue
        for k in range(s, e):
            if not edge_valid[k] or edge_placed[k]:
                continue
            j = int(idx[k])
            if j < 0 or j >= v:
                continue
            pos = int(cursor[j])
            cursor[j] += 1
            if 0 <= pos < e_cnt:
                bwd_idx[pos] = i
                bwd_lw[pos] = fwd_lw[k]
            edge_placed[k] = True
    return fwd_lw, bwd_ip, bwd_idx, bwd_lw


def nearest_nodes_batch(
    queries_xyz: NDArray[np.float32],
    node_coords_xyz: NDArray[np.float32],
    *,
    use_native: bool = True,
) -> NDArray[np.int32]:
    """O(1)-scratch OpenMP nearest NavMesh node index for (..., 3) world positions."""
    q = np.ascontiguousarray(queries_xyz, dtype=np.float32)
    nodes = np.ascontiguousarray(node_coords_xyz, dtype=np.float32)
    if q.ndim < 1 or q.shape[-1] != 3:
        raise ValueError(f"Expected queries_xyz with shape (..., 3), got {q.shape}")
    if nodes.ndim != 2 or nodes.shape[1] != 3:
        raise ValueError(f"Expected node_coords_xyz with shape (V, 3), got {nodes.shape}")
    lead = q.shape[:-1]
    q_flat = q.reshape(-1, 3)
    if q_flat.shape[0] == 0:
        return np.empty(lead, dtype=np.int32)
    if nodes.shape[0] == 0:
        return np.zeros(lead, dtype=np.int32)

    out = np.zeros(q_flat.shape[0], dtype=np.int32)
    if use_native and _BACKEND.available:
        _BACKEND.lib.e_audit_nearest_nodes(
            _ptr_f32(q_flat),
            ctypes.c_int64(q_flat.shape[0]),
            _ptr_f32(nodes),
            ctypes.c_int64(nodes.shape[0]),
            _ptr_i32(out),
        )
        return out.reshape(lead)

    q64 = q_flat.astype(np.float64)
    n64 = nodes.astype(np.float64)
    q_valid = np.all(np.isfinite(q64), axis=-1)
    n_valid = np.all(np.isfinite(n64), axis=-1)
    if not np.any(n_valid):
        return out.reshape(lead)
    safe_n64 = np.where(n_valid[:, None], n64, 0.0)
    safe_q64 = np.where(q_valid[:, None], q64, 0.0)
    diff = safe_q64[:, None, :] - safe_n64[None, :, :]
    d2 = np.sum(diff * diff, axis=-1)
    d2[:, ~n_valid] = np.inf
    idx = np.argmin(d2, axis=-1).astype(np.int32)
    idx[~q_valid] = 0
    return np.asarray(idx, dtype=np.int32).reshape(lead)


def team_potentials_round_native(
    node_coords: NDArray[np.float32],
    team_pos: NDArray[np.float32],
    team_yaws_deg: NDArray[np.float32],
    team_alive: NDArray[np.bool_],
    team_flash: NDArray[np.float32],
    smoke_xyz: NDArray[np.float32],
    smoke_offsets: NDArray[np.int32],
    sound_xyz: NDArray[np.float32],
    sound_half_ranges: NDArray[np.float32],
    sound_offsets: NDArray[np.int32],
    *,
    smoke_radius: float = 144.0,
    los_killing_potential: float = 6.0,
    acoustic_sigma: float = 220.0,
    half_fov_deg: float = 53.13,
    use_native: bool = True,
) -> NDArray[np.float64] | None:
    """Compute entire (T, V) Team-Union Feynman-Kac potential in ONE C++20 OpenMP pass."""
    if not (use_native and _BACKEND.available):
        return None
    nc = np.ascontiguousarray(node_coords, dtype=np.float32)
    tp = np.ascontiguousarray(team_pos, dtype=np.float32)
    ty = np.ascontiguousarray(team_yaws_deg, dtype=np.float32)
    ta = np.ascontiguousarray(team_alive, dtype=np.uint8)
    tf = np.ascontiguousarray(team_flash, dtype=np.float32)
    sm = np.ascontiguousarray(smoke_xyz, dtype=np.float32)
    smo = np.ascontiguousarray(smoke_offsets, dtype=np.int32)
    sn = np.ascontiguousarray(sound_xyz, dtype=np.float32)
    snr = np.ascontiguousarray(sound_half_ranges, dtype=np.float32)
    sno = np.ascontiguousarray(sound_offsets, dtype=np.int32)

    if nc.ndim != 2 or nc.shape[1] != 3:
        raise ValueError(f"Expected node_coords (V, 3), got {nc.shape}")
    if tp.ndim != 3 or tp.shape[2] != 3:
        raise ValueError(f"Expected team_pos (T, K, 3), got {tp.shape}")
    t_len, k_team = int(tp.shape[0]), int(tp.shape[1])
    v = int(nc.shape[0])
    if ty.shape != (t_len, k_team) or ta.shape != (t_len, k_team) or tf.shape != (t_len, k_team):
        raise ValueError("team_yaws_deg, team_alive, team_flash must match shape (T, K)")
    if sm.ndim != 2 or sm.shape[1] != 3 or smo.shape != (t_len + 1,):
        raise ValueError("Invalid smoke_xyz or smoke_offsets shape")
    if sn.ndim != 2 or sn.shape[1] != 3 or snr.shape != (sn.shape[0],) or sno.shape != (t_len + 1,):
        raise ValueError("Invalid sound_xyz, sound_half_ranges, or sound_offsets shape")

    out = np.zeros((t_len, v), dtype=np.float64)
    if t_len == 0 or v == 0:
        return out

    smo = _sanitize_offsets(smo, int(sm.shape[0]))
    sno = _sanitize_offsets(sno, int(sn.shape[0]))

    _BACKEND.lib.e_audit_team_potentials_round(
        _ptr_f32(nc),
        ctypes.c_int64(v),
        _ptr_f32(tp),
        _ptr_f32(ty),
        _ptr_u8(ta),
        _ptr_f32(tf),
        ctypes.c_int64(t_len),
        ctypes.c_int32(k_team),
        _ptr_f32(sm),
        _ptr_i32(smo),
        _ptr_f32(sn),
        _ptr_f32(snr),
        _ptr_i32(sno),
        ctypes.c_double(smoke_radius),
        ctypes.c_double(los_killing_potential),
        ctypes.c_double(acoustic_sigma),
        ctypes.c_double(half_fov_deg),
        _ptr_f64(out),
    )
    return out


def sb_sample_round_native(
    fwd_indptr: NDArray[np.int32],
    fwd_indices: NDArray[np.int32],
    fwd_log_w: NDArray[np.float64],
    bwd_indptr: NDArray[np.int32],
    bwd_indices: NDArray[np.int32],
    bwd_log_w: NDArray[np.float64],
    potentials: NDArray[np.float64],
    *,
    pin_nodes_arr: NDArray[np.int32] | None = None,
    prior_log_prob: NDArray[np.float64] | None = None,
    num_samples: int = 64,
    seed: int = 42,
    return_log_gamma: bool = True,
    use_native: bool = True,
) -> tuple[NDArray[np.int32], NDArray[np.float64] | None] | None:
    """Run full Forward-Backward + M-sample OpenMP ancestral sampling in ONE C++20 call."""
    if not (use_native and _BACKEND.available):
        return None
    if num_samples < 0:
        raise ValueError(f"num_samples must be >= 0, got {num_samples}")
    pot = np.ascontiguousarray(potentials, dtype=np.float64)
    if pot.ndim != 2:
        raise ValueError(f"Expected 2D potentials (T, V), got {pot.shape}")
    steps, v = int(pot.shape[0]), int(pot.shape[1])
    f_ip = np.ascontiguousarray(fwd_indptr, dtype=np.int32)
    f_idx = np.ascontiguousarray(fwd_indices, dtype=np.int32)
    f_lw = np.ascontiguousarray(fwd_log_w, dtype=np.float64)
    b_ip = np.ascontiguousarray(bwd_indptr, dtype=np.int32)
    b_idx = np.ascontiguousarray(bwd_indices, dtype=np.int32)
    b_lw = np.ascontiguousarray(bwd_log_w, dtype=np.float64)
    if f_ip.shape != (v + 1,) or b_ip.shape != (v + 1,):
        raise ValueError("fwd_indptr and bwd_indptr must have shape (V + 1,)")
    if f_idx.ndim != 1 or f_lw.shape != f_idx.shape or b_idx.ndim != 1 or b_lw.shape != b_idx.shape:
        raise ValueError("CSR indices and log-weight arrays must be 1D with matching lengths")

    # Keep contiguous optional buffers bound to local variables across the ctypes call (GC-safe!)
    pin_buf = (
        np.ascontiguousarray(pin_nodes_arr, dtype=np.int32)
        if pin_nodes_arr is not None
        else None
    )
    prior_buf = (
        np.ascontiguousarray(prior_log_prob, dtype=np.float64)
        if prior_log_prob is not None
        else None
    )
    if pin_buf is not None and pin_buf.shape != (steps,):
        raise ValueError(f"Expected pin_nodes_arr shape ({steps},), got {pin_buf.shape}")
    if prior_buf is not None and prior_buf.shape != (v,):
        raise ValueError(f"Expected prior_log_prob shape ({v},), got {prior_buf.shape}")

    out_trajs = np.zeros((num_samples, steps), dtype=np.int32)
    out_lg = np.empty((steps, v), dtype=np.float64) if return_log_gamma else None
    if steps == 0 or v == 0:
        return out_trajs, out_lg

    f_ip = _sanitize_offsets(f_ip, int(f_idx.shape[0]))
    b_ip = _sanitize_offsets(b_ip, int(b_idx.shape[0]))

    _BACKEND.lib.e_audit_sb_sample_round(
        _ptr_i32(f_ip),
        _ptr_i32(f_idx),
        _ptr_f64(f_lw),
        _ptr_i32(b_ip),
        _ptr_i32(b_idx),
        _ptr_f64(b_lw),
        _ptr_f64(pot),
        _ptr_i32(pin_buf),
        _ptr_f64(prior_buf),
        ctypes.c_int64(steps),
        ctypes.c_int64(v),
        ctypes.c_int64(num_samples),
        ctypes.c_uint64(seed & 0xFFFFFFFFFFFFFFFF),
        _ptr_i32(out_trajs),
        _ptr_f64(out_lg),
    )
    return out_trajs, out_lg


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
    """Fused OpenMP C++20 occluded crosshair alignment over K = 1 + M candidate trajectories."""
    if not (use_native and _BACKEND.available):
        return None
    pp = np.ascontiguousarray(player_pos, dtype=np.float32)
    py = np.ascontiguousarray(player_yaw_deg, dtype=np.float32)
    pi = np.ascontiguousarray(player_pitch_deg, dtype=np.float32)
    et = np.ascontiguousarray(enemy_trajs, dtype=np.float32)
    om = np.ascontiguousarray(occluded_mask, dtype=np.uint8)
    if et.ndim != 3 or et.shape[2] != 3:
        raise ValueError(f"Expected enemy_trajs shape (K, T, 3), got {et.shape}")
    k_cand, steps, _ = et.shape
    if (
        pp.shape != (steps, 3)
        or py.shape != (steps,)
        or pi.shape != (steps,)
        or om.shape != (steps,)
    ):
        raise ValueError("player_pos, yaw, pitch, and occluded_mask must align with T")
    out = np.zeros(k_cand, dtype=np.float64)
    if k_cand == 0 or steps == 0:
        return out

    _BACKEND.lib.e_audit_occluded_align_scores(
        _ptr_f32(pp),
        _ptr_f32(py),
        _ptr_f32(pi),
        _ptr_f32(et),
        _ptr_u8(om),
        ctypes.c_int64(k_cand),
        ctypes.c_int64(steps),
        ctypes.c_double(sharpness_deg),
        _ptr_f64(out),
    )
    return out


def mu_law_quantize_np(
    values: NDArray[np.float32],
    *,
    max_abs: float = 45.0,
    mu: float = 255.0,
    num_bins: int = 256,
    use_native: bool = True,
) -> NDArray[np.int32]:
    """Quantize continuous deltas into [0, num_bins - 1] using mu-law companding."""
    arr = np.ascontiguousarray(values, dtype=np.float32)
    if arr.size == 0:
        return np.empty(arr.shape, dtype=np.int32)
    if num_bins <= 1:
        return np.zeros(arr.shape, dtype=np.int32)
    flat = arr.reshape(-1)
    out = np.zeros(flat.shape[0], dtype=np.int32)

    if use_native and _BACKEND.available:
        _BACKEND.lib.e_audit_mu_law_quantize(
            _ptr_f32(flat),
            ctypes.c_int64(flat.shape[0]),
            ctypes.c_float(max_abs),
            ctypes.c_float(mu),
            ctypes.c_int32(num_bins),
            _ptr_i32(out),
        )
        return out.reshape(arr.shape)

    safe_max = float(max_abs) if (math.isfinite(max_abs) and max_abs > 1e-6) else 1e-6
    use_mu = math.isfinite(mu) and mu > 1e-6
    safe_mu = float(mu) if use_mu else 0.0
    f64 = flat.astype(np.float64)
    with np.errstate(over="ignore", invalid="ignore"):
        norm = np.where(
            np.isnan(f64),
            0.0,
            np.where(
                np.isposinf(f64),
                1.0,
                np.where(np.isneginf(f64), -1.0, np.clip(f64 / safe_max, -1.0, 1.0)),
            ),
        )
        if use_mu:
            sign = np.where(norm >= 0.0, 1.0, -1.0)
            companded = sign * np.log1p(safe_mu * np.abs(norm)) / math.log1p(safe_mu)
        else:
            companded = norm
        idx = np.rint((companded + 1.0) * ((num_bins - 1) * 0.5))
        idx = np.where(np.isfinite(idx), idx, float(num_bins // 2))
    clipped: NDArray[np.int32] = np.clip(idx, 0, num_bins - 1).astype(np.int32).reshape(arr.shape)
    return clipped


def sb_rabiner_sample_round_native(
    fwd_indptr: NDArray[np.int32],
    fwd_indices: NDArray[np.int32],
    fwd_w: NDArray[np.float64],
    bwd_indptr: NDArray[np.int32],
    bwd_indices: NDArray[np.int32],
    bwd_w: NDArray[np.float64],
    potentials: NDArray[np.float64],
    *,
    pin_nodes_arr: NDArray[np.int32] | None = None,
    prior_prob: NDArray[np.float64] | None = None,
    num_samples: int = 64,
    causal_only: bool = False,
    seed: int = 42,
    return_gamma: bool = True,
    use_native: bool = True,
) -> tuple[NDArray[np.int32], NDArray[np.float64] | None, float] | None:
    """Rabiner linear-domain scaled Forward-Backward / Causal Filter + M-sample C++20 sampler."""
    if not (use_native and _BACKEND.available):
        return None
    if num_samples < 0:
        raise ValueError(f"num_samples must be >= 0, got {num_samples}")
    pot = np.ascontiguousarray(potentials, dtype=np.float64)
    if pot.ndim != 2:
        raise ValueError(f"Expected 2D potentials (T, V), got {pot.shape}")
    steps, v = int(pot.shape[0]), int(pot.shape[1])
    f_ip = np.ascontiguousarray(fwd_indptr, dtype=np.int32)
    f_idx = np.ascontiguousarray(fwd_indices, dtype=np.int32)
    fw = np.ascontiguousarray(fwd_w, dtype=np.float64)
    b_ip = np.ascontiguousarray(bwd_indptr, dtype=np.int32)
    b_idx = np.ascontiguousarray(bwd_indices, dtype=np.int32)
    bw = np.ascontiguousarray(bwd_w, dtype=np.float64)
    if f_ip.shape != (v + 1,) or b_ip.shape != (v + 1,):
        raise ValueError("fwd_indptr and bwd_indptr must have shape (V + 1,)")
    if f_idx.ndim != 1 or fw.shape != f_idx.shape or b_idx.ndim != 1 or bw.shape != b_idx.shape:
        raise ValueError("CSR indices and weight arrays must be 1D with matching lengths")

    pin_buf = (
        np.ascontiguousarray(pin_nodes_arr, dtype=np.int32)
        if pin_nodes_arr is not None
        else None
    )
    prior_buf = (
        np.ascontiguousarray(prior_prob, dtype=np.float64)
        if prior_prob is not None
        else None
    )
    if pin_buf is not None and pin_buf.shape != (steps,):
        raise ValueError(f"Expected pin_nodes_arr shape ({steps},), got {pin_buf.shape}")
    if prior_buf is not None and prior_buf.shape != (v,):
        raise ValueError(f"Expected prior_prob shape ({v},), got {prior_buf.shape}")

    out_trajs = np.zeros((num_samples, steps), dtype=np.int32)
    out_gamma = np.empty((steps, v), dtype=np.float64) if return_gamma else None
    if steps == 0 or v == 0:
        return out_trajs, out_gamma, 0.0

    f_ip = _sanitize_offsets(f_ip, int(f_idx.shape[0]))
    b_ip = _sanitize_offsets(b_ip, int(b_idx.shape[0]))
    log_z = ctypes.c_double(0.0)

    _BACKEND.lib.e_audit_sb_rabiner_sample_round(
        _ptr_i32(f_ip),
        _ptr_i32(f_idx),
        _ptr_f64(fw),
        _ptr_i32(b_ip),
        _ptr_i32(b_idx),
        _ptr_f64(bw),
        _ptr_f64(pot),
        _ptr_i32(pin_buf),
        _ptr_f64(prior_buf),
        ctypes.c_int64(steps),
        ctypes.c_int64(v),
        ctypes.c_int64(num_samples),
        ctypes.c_int32(1 if causal_only else 0),
        ctypes.c_uint64(seed & 0xFFFFFFFFFFFFFFFF),
        _ptr_i32(out_trajs),
        _ptr_f64(out_gamma),
        ctypes.byref(log_z),
    )
    return out_trajs, out_gamma, float(log_z.value)


def pmbm_exact5_batch(
    log_lik_batch: NDArray[np.float64],
    *,
    use_native: bool = True,
) -> NDArray[np.float64] | None:
    """Batched exact 5!=120 PMBM marginal association matrix over (B, N, N) in C++20."""
    if not (use_native and _BACKEND.available):
        return None
    arr = np.ascontiguousarray(log_lik_batch, dtype=np.float64)
    if arr.ndim != 3 or arr.shape[1] != arr.shape[2] or not 1 <= arr.shape[1] <= 5:
        raise ValueError(f"Expected (B, N, N) with 1 <= N <= 5, got {arr.shape}")
    b, n, _ = arr.shape
    out = np.empty((b, n, n), dtype=np.float64)
    if b == 0:
        return out
    _BACKEND.lib.e_audit_pmbm_exact5(
        _ptr_f64(arr),
        ctypes.c_int64(b),
        ctypes.c_int32(n),
        _ptr_f64(out),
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
    team_flash: NDArray[np.float32],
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
    use_native: bool = True,
) -> NDArray[np.float64] | None:
    """Full-round PVS + 3D eye-height + HE-carved smoke + Steam Audio potential kernel."""
    if not (use_native and _BACKEND.available):
        return None
    nc = np.ascontiguousarray(node_coords, dtype=np.float32)
    tn = np.ascontiguousarray(team_nodes, dtype=np.int32)
    tp = np.ascontiguousarray(team_pos, dtype=np.float32)
    ty = np.ascontiguousarray(team_yaws_deg, dtype=np.float32)
    tpi = np.ascontiguousarray(team_pitches_deg, dtype=np.float32)
    td = np.ascontiguousarray(team_duck, dtype=np.float32)
    ta = np.ascontiguousarray(team_alive, dtype=np.uint8)
    tf = np.ascontiguousarray(team_flash, dtype=np.float32)
    sm = np.ascontiguousarray(smoke_xyz, dtype=np.float32)
    smo = np.ascontiguousarray(smoke_offsets, dtype=np.int32)
    sn = np.ascontiguousarray(sound_xyz, dtype=np.float32)
    snr = np.ascontiguousarray(sound_half_ranges, dtype=np.float32)
    sno = np.ascontiguousarray(sound_offsets, dtype=np.int32)

    if nc.ndim != 2 or nc.shape[1] != 3:
        raise ValueError(f"Expected node_coords (V, 3), got {nc.shape}")
    if tp.ndim != 3 or tp.shape[2] != 3:
        raise ValueError(f"Expected team_pos (T, K, 3), got {tp.shape}")
    t_len, k_team = int(tp.shape[0]), int(tp.shape[1])
    v = int(nc.shape[0])
    tk = (t_len, k_team)
    if (
        tn.shape != tk
        or ty.shape != tk
        or tpi.shape != tk
        or td.shape != tk
        or ta.shape != tk
        or tf.shape != tk
    ):
        raise ValueError("All per-teammate arrays must match shape (T, K)")
    if sm.ndim != 2 or sm.shape[1] != 3 or smo.shape != (t_len + 1,):
        raise ValueError("Invalid smoke_xyz or smoke_offsets shape")
    if sn.ndim != 2 or sn.shape[1] != 3 or snr.shape != (sn.shape[0],) or sno.shape != (t_len + 1,):
        raise ValueError("Invalid sound_xyz, sound_half_ranges, or sound_offsets shape")

    pvs_b = (
        np.ascontiguousarray(pvs_any_bits, dtype=np.uint64)
        if pvs_any_bits is not None
        else None
    )
    pvs_f = np.ascontiguousarray(pvs_frac_u8, dtype=np.uint8) if pvs_frac_u8 is not None else None
    he_x = np.ascontiguousarray(he_xyz, dtype=np.float32) if he_xyz is not None else None
    he_o = np.ascontiguousarray(he_offsets, dtype=np.int32) if he_offsets is not None else None
    sn_n = np.ascontiguousarray(sound_nodes, dtype=np.int32) if sound_nodes is not None else None

    required_words = (v + 63) // 64
    if pvs_b is not None and (
        pvs_b.ndim != 2 or pvs_b.shape[0] != v or pvs_b.shape[1] < required_words
    ):
        raise ValueError(
            f"Expected pvs_any_bits shape ({v}, >={required_words}), got {pvs_b.shape}"
        )
    if pvs_f is not None and pvs_f.shape != (v, v):
        raise ValueError(f"Expected pvs_frac_u8 shape ({v}, {v}), got {pvs_f.shape}")
    if (he_x is None) != (he_o is None):
        he_x = None
        he_o = None
    elif (
        he_x is not None
        and he_o is not None
        and (he_x.ndim != 2 or he_x.shape[1] != 3 or he_o.shape != (t_len + 1,))
    ):
        raise ValueError("Invalid he_xyz or he_offsets shape")
    if sn_n is not None and sn_n.shape != (sn.shape[0],):
        raise ValueError(f"Expected sound_nodes shape ({sn.shape[0]},), got {sn_n.shape}")

    out = np.zeros((t_len, v), dtype=np.float64)
    if t_len == 0 or v == 0:
        return out

    smo = _sanitize_offsets(smo, int(sm.shape[0]))
    sno = _sanitize_offsets(sno, int(sn.shape[0]))
    if he_x is not None and he_o is not None:
        he_o = _sanitize_offsets(he_o, int(he_x.shape[0]))
    pvs_words = int(pvs_b.shape[1]) if pvs_b is not None else 0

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
        ctypes.c_int64(t_len),
        ctypes.c_int32(k_team),
        _ptr_f32(sm),
        _ptr_i32(smo),
        _ptr_f32(he_x),
        _ptr_i32(he_o),
        _ptr_f32(sn),
        _ptr_f32(snr),
        _ptr_i32(sn_n),
        _ptr_i32(sno),
        ctypes.c_double(smoke_radius),
        ctypes.c_double(he_hole_radius),
        ctypes.c_double(wall_audio_atten),
        ctypes.c_double(los_killing_potential),
        ctypes.c_double(acoustic_sigma),
        ctypes.c_double(half_hfov_deg),
        ctypes.c_double(half_vfov_deg),
        _ptr_f64(out),
    )
    return out


def nav_apsp_native(
    out_indptr: NDArray[np.int32],
    out_indices: NDArray[np.int32],
    out_dists: NDArray[np.float32],
    *,
    return_next_hop: bool = True,
    use_native: bool = True,
) -> tuple[NDArray[np.float32], NDArray[np.int32] | None]:
    """All-pairs geodesic shortest-path distance matrix D_G(u, v) + next-hop table."""
    ip = np.ascontiguousarray(out_indptr, dtype=np.int32)
    idx = np.ascontiguousarray(out_indices, dtype=np.int32)
    ds = np.ascontiguousarray(out_dists, dtype=np.float32)
    if ip.ndim != 1 or ip.shape[0] < 1 or idx.ndim != 1 or ds.ndim != 1:
        raise ValueError("Expected 1D CSR arrays with len(out_indptr) >= 1")
    if idx.shape[0] != ds.shape[0]:
        raise ValueError(f"out_indices length {idx.shape[0]} != out_dists length {ds.shape[0]}")

    v = int(ip.shape[0] - 1)
    dist_mat = np.full((v, v), np.inf, dtype=np.float32)
    hop_mat = np.empty((v, v), dtype=np.int32) if return_next_hop else None
    if v == 0:
        return dist_mat, hop_mat

    ip = _sanitize_offsets(ip, int(idx.shape[0]))

    if use_native and _BACKEND.available:
        _BACKEND.lib.e_audit_nav_apsp(
            _ptr_i32(ip),
            _ptr_i32(idx),
            _ptr_f32(ds),
            ctypes.c_int64(v),
            _ptr_f32(dist_mat),
            _ptr_i32(hop_mat),
        )
        return dist_mat, hop_mat

    import heapq

    max_e = int(ip[v])
    for src in range(v):
        dist_mat[src, src] = 0.0
        if hop_mat is not None:
            hop_mat[src, :] = src
        if max_e <= 0:
            continue
        pq: list[tuple[float, int]] = [(0.0, src)]
        while pq:
            d, u = heapq.heappop(pq)
            if u < 0 or u >= v or d > float(dist_mat[src, u]):
                continue
            s, e = int(ip[u]), int(ip[u + 1])
            if s < 0 or e <= s or s >= max_e or e > max_e:
                continue
            for k in range(s, e):
                nxt = int(idx[k])
                if nxt < 0 or nxt >= v or nxt == u:
                    continue
                w = float(ds[k])
                if not math.isfinite(w) or w < 0.0:
                    continue
                nd = d + w
                if math.isfinite(nd) and nd < float(dist_mat[src, nxt]):
                    dist_mat[src, nxt] = nd
                    if hop_mat is not None:
                        hop_mat[src, nxt] = nxt if u == src else int(hop_mat[src, u])
                    heapq.heappush(pq, (nd, nxt))
    return dist_mat, hop_mat


def kinetic_ctmc_step_native(
    indptr: NDArray[np.int32],
    indices: NDArray[np.int32],
    p_weights: NDArray[np.float64],
    state_in: NDArray[np.float64],
    *,
    gamma_dt: float = 1.5,
    order_p: int = 5,
    use_native: bool = True,
) -> NDArray[np.float64]:
    """Exact Jensen-uniformized 5V Kinetic CTMC step (positivity-preserving, zero exp/log)."""
    ip = np.ascontiguousarray(indptr, dtype=np.int32)
    idx = np.ascontiguousarray(indices, dtype=np.int32)
    pw = np.ascontiguousarray(p_weights, dtype=np.float64)
    st = np.ascontiguousarray(state_in, dtype=np.float64)
    if ip.ndim != 1 or idx.ndim != 1 or pw.ndim != 1 or st.ndim != 1:
        raise ValueError("Expected 1D CSR arrays and 1D state_in")
    n = int(st.shape[0])
    if ip.shape[0] != n + 1:
        raise ValueError(f"indptr length {ip.shape[0]} != n_states + 1 ({n + 1})")
    if idx.shape[0] != pw.shape[0]:
        raise ValueError(f"indices length {idx.shape[0]} != p_weights length {pw.shape[0]}")
    if n == 0:
        return np.empty(0, dtype=np.float64)

    ip = _sanitize_offsets(ip, int(idx.shape[0]))
    out = np.empty(n, dtype=np.float64)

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

    unif = 1.0 / float(n)
    cur = np.where(np.isfinite(st) & (st > 0.0), st, 0.0)
    in_sum = float(np.sum(cur))
    if in_sum > 1e-300 and math.isfinite(in_sum):
        cur = cur / in_sum
    else:
        cur = np.full(n, unif, dtype=np.float64)

    safe_gdt = float(gamma_dt) if (math.isfinite(gamma_dt) and gamma_dt > 0.0) else 0.0
    max_e = int(ip[n])
    safe_p = min(int(order_p), 4096) if (safe_gdt > 0.0 and max_e > 0 and order_p > 0) else 0

    if safe_p == 0:
        coeffs = [1.0]
    else:
        log_gdt = math.log(safe_gdt)
        log_c = [0.0] + [k * log_gdt - math.lgamma(k + 1.0) for k in range(1, safe_p + 1)]
        max_lc = max(log_c)
        coeffs = [math.exp(lc - max_lc) if (lc - max_lc) > -745.0 else 0.0 for lc in log_c]

    safe_pw = np.where(np.isfinite(pw) & (pw > 0.0), pw, 0.0)
    out[:] = coeffs[0] * cur
    for k in range(1, safe_p + 1):
        nxt = np.zeros(n, dtype=np.float64)
        for i in range(n):
            s, e = int(ip[i]), int(ip[i + 1])
            if s < 0 or e <= s or s >= max_e or e > max_e:
                continue
            nbrs = idx[s:e]
            valid = (nbrs >= 0) & (nbrs < n)
            if np.any(valid):
                acc = float(np.dot(cur[nbrs[valid]], safe_pw[s:e][valid]))
                nxt[i] = acc if (math.isfinite(acc) and acc > 0.0) else 0.0
        out += coeffs[k] * nxt
        cur = nxt

    out = np.where(np.isfinite(out) & (out > 0.0), out, 0.0)
    total = float(np.sum(out))
    if total > 1e-300 and math.isfinite(total):
        out /= total
    else:
        out.fill(unif)
    return out


def dma_multimodal_scores_native(
    player_pos: NDArray[np.float32],
    player_nodes: NDArray[np.int32],
    player_vel_xy: NDArray[np.float32],
    player_yaw_deg: NDArray[np.float32],
    player_pitch_deg: NDArray[np.float32],
    player_vuln: NDArray[np.float32],
    enemy_trajs_xyz: NDArray[np.float32],
    enemy_trajs_node: NDArray[np.int32],
    occluded_mask: NDArray[np.bool_],
    *,
    site_affinity: NDArray[np.float32] | None = None,
    apsp_dist: NDArray[np.float32] | None = None,
    num_nodes: int = 0,
    side_sign: float = 1.0,
    sharpness_deg: float = 12.0,
    use_native: bool = True,
) -> NDArray[np.float64] | None:
    """Fused 4-channel DMA-radar scorer: [aim, vuln_ttc, asym_clear, macro_rot] over (K, 4)."""
    if not (use_native and _BACKEND.available):
        return None
    pp = np.ascontiguousarray(player_pos, dtype=np.float32)
    pn = np.ascontiguousarray(player_nodes, dtype=np.int32)
    pv = np.ascontiguousarray(player_vel_xy, dtype=np.float32)
    py = np.ascontiguousarray(player_yaw_deg, dtype=np.float32)
    ppi = np.ascontiguousarray(player_pitch_deg, dtype=np.float32)
    pvu = np.ascontiguousarray(player_vuln, dtype=np.float32)
    et = np.ascontiguousarray(enemy_trajs_xyz, dtype=np.float32)
    en = np.ascontiguousarray(enemy_trajs_node, dtype=np.int32)
    om = np.ascontiguousarray(occluded_mask, dtype=np.uint8)
    sa = (
        np.ascontiguousarray(site_affinity, dtype=np.float32)
        if site_affinity is not None
        else None
    )
    ad = np.ascontiguousarray(apsp_dist, dtype=np.float32) if apsp_dist is not None else None

    if et.ndim != 3 or et.shape[2] != 3:
        raise ValueError(f"Expected enemy_trajs_xyz shape (K, T, 3), got {et.shape}")
    k_cand, steps, _ = et.shape
    if (
        en.shape != (k_cand, steps)
        or pp.shape != (steps, 3)
        or pn.shape != (steps,)
        or pv.shape != (steps,)
        or py.shape != (steps,)
        or ppi.shape != (steps,)
        or pvu.shape != (steps,)
        or om.shape != (steps,)
    ):
        raise ValueError("Player and enemy trajectory arrays must have consistent (K, T) shapes")

    if num_nodes > 0:
        v = int(num_nodes)
    elif sa is not None:
        v = int(sa.shape[0])
    elif ad is not None:
        v = int(ad.shape[0])
    else:
        v = 0

    if sa is not None and (sa.ndim != 1 or sa.shape[0] < v):
        raise ValueError(f"Expected site_affinity shape (>={v},), got {sa.shape}")
    if ad is not None and (ad.ndim != 2 or ad.shape[0] != ad.shape[1] or ad.shape[0] < v):
        raise ValueError(f"Expected apsp_dist square shape (>={v}, >={v}), got {ad.shape}")

    out = np.zeros((k_cand, 4), dtype=np.float64)
    if k_cand == 0 or steps == 0:
        return out

    _BACKEND.lib.e_audit_dma_multimodal_scores(
        _ptr_f32(pp),
        _ptr_i32(pn),
        _ptr_f32(pv),
        _ptr_f32(py),
        _ptr_f32(ppi),
        _ptr_f32(pvu),
        _ptr_f32(sa),
        _ptr_f32(ad),
        ctypes.c_int64(v),
        _ptr_f32(et),
        _ptr_i32(en),
        _ptr_u8(om),
        ctypes.c_int64(k_cand),
        ctypes.c_int64(steps),
        ctypes.c_double(side_sign),
        ctypes.c_double(sharpness_deg),
        _ptr_f64(out),
    )
    return out
