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
    max_out = np.empty(b, dtype=np.float64)
    traj_out = np.empty((b, t), dtype=np.float64) if return_trajectory else None

    if use_native and _BACKEND.available:
        traj_ptr = (
            traj_out.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
            if traj_out is not None
            else ctypes.POINTER(ctypes.c_double)()
        )
        _BACKEND.lib.e_audit_cusum_batch(
            arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            ctypes.c_int64(b),
            ctypes.c_int64(t),
            ctypes.c_double(drift),
            max_out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            traj_ptr,
        )
        return max_out, traj_out

    for i in range(b):
        c = 0.0
        max_c = 0.0
        for step in range(t):
            c = max(0.0, c + float(arr[i, step]) - drift)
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
    out = np.empty(b, dtype=np.float64)

    if use_native and _BACKEND.available:
        _BACKEND.lib.e_audit_eprocess_batch(
            arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            ctypes.c_int64(b),
            ctypes.c_int64(t),
            ctypes.c_double(eta),
            ctypes.c_double(gamma),
            ctypes.c_double(psi),
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        )
        return out

    exponents = np.clip(gamma * arr - psi, -20.0, 20.0)
    e_vals = np.maximum(1e-12, 1.0 + eta * (np.exp(exponents) - 1.0))
    cum_log = np.cumsum(np.log(e_vals), axis=1)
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
    b, r = e.shape
    rhos = np.ascontiguousarray(toggle_grid, dtype=np.float64)
    weights = np.array([1.0 / ((k + 1) ** 2) for k in range(len(toggle_grid))], dtype=np.float64)
    weights /= weights.sum()
    log_w = np.ascontiguousarray(np.log(weights), dtype=np.float64)

    out_mix = np.empty(b, dtype=np.float64)
    out_esr = np.empty(b, dtype=np.float64)

    if use_native and _BACKEND.available:
        _BACKEND.lib.e_audit_mixture_and_esr(
            e.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            ctypes.c_int64(b),
            ctypes.c_int64(r),
            rhos.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            log_w.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            ctypes.c_int32(len(toggle_grid)),
            out_mix.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            out_esr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        )
        return out_mix, out_esr

    log_terms = np.empty((len(toggle_grid), b, r), dtype=np.float64)
    for k, rho in enumerate(toggle_grid):
        step_e = np.maximum(1e-12, (1.0 - rho) + rho * np.maximum(e, 0.0))
        log_terms[k] = float(log_w[k]) + np.cumsum(np.log(step_e), axis=1)
    m_max = np.max(log_terms, axis=0)
    mix_lw = m_max + np.log(np.sum(np.exp(log_terms - m_max[None, :, :]), axis=0))
    out_mix = np.asarray(np.maximum(0.0, np.max(mix_lw, axis=1)), dtype=np.float64)

    curr = np.zeros(b, dtype=np.float64)
    max_sr = np.zeros(b, dtype=np.float64)
    for step in range(r):
        curr = (curr + 1.0) * np.maximum(e[:, step], 0.0)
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
    n = int(ls.shape[0])
    out = np.empty(n, dtype=np.float64)

    if use_native and _BACKEND.available:
        _BACKEND.lib.e_audit_csr_log_step(
            ip.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            idx.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            lw.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            ls.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            ctypes.c_int64(n),
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        )
        return out

    neg_inf = -1e30
    for i in range(n):
        s, e = int(ip[i]), int(ip[i + 1])
        if s >= e:
            out[i] = neg_inf
            continue
        vals = ls[idx[s:e]] + lw[s:e]
        m = float(np.max(vals))
        out[i] = neg_inf if m <= neg_inf * 0.5 else m + float(np.log(np.sum(np.exp(vals - m))))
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
    v = int(ip.shape[0] - 1)
    e_cnt = int(idx.shape[0])

    fwd_lw = np.empty(e_cnt, dtype=np.float64)
    bwd_ip = np.empty(v + 1, dtype=np.int32)
    bwd_idx = np.empty(e_cnt, dtype=np.int32)
    bwd_lw = np.empty(e_cnt, dtype=np.float64)

    if use_native and _BACKEND.available:
        _BACKEND.lib.e_audit_nav_build_transitions(
            ip.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            idx.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            dists.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            ctypes.c_int64(v),
            ctypes.c_int64(e_cnt),
            ctypes.c_double(stay_prob),
            ctypes.c_double(step_scale_units),
            fwd_lw.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            bwd_ip.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            bwd_idx.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            bwd_lw.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        )
        return fwd_lw, bwd_ip, bwd_idx, bwd_lw

    raw_w = np.zeros(e_cnt, dtype=np.float64)
    out_sum = np.zeros(v, dtype=np.float64)
    counts = np.zeros(v, dtype=np.int32)
    for i in range(v):
        s, e = int(ip[i]), int(ip[i + 1])
        for k in range(s, e):
            j = int(idx[k])
            if j == i:
                w = stay_prob
            else:
                w = (1.0 - stay_prob) * math.exp(-float(dists[k]) / step_scale_units)
            raw_w[k] = max(w, 1e-12)
            out_sum[j] += raw_w[k]
            counts[j] += 1
    for k in range(e_cnt):
        fwd_lw[k] = math.log(raw_w[k] / max(out_sum[int(idx[k])], 1e-12))
    bwd_ip[0] = 0
    np.cumsum(counts, out=bwd_ip[1:])
    cursor = bwd_ip[:-1].copy()
    for i in range(v):
        s, e = int(ip[i]), int(ip[i + 1])
        for k in range(s, e):
            j = int(idx[k])
            pos = int(cursor[j])
            bwd_idx[pos] = i
            bwd_lw[pos] = fwd_lw[k]
            cursor[j] += 1
    return fwd_lw, bwd_ip, bwd_idx, bwd_lw


def nearest_nodes_batch(
    queries_xyz: NDArray[np.float32],
    node_coords_xyz: NDArray[np.float32],
    *,
    use_native: bool = True,
) -> NDArray[np.int32]:
    """O(1)-scratch OpenMP nearest NavMesh node index for (..., 3) world positions."""
    q = np.ascontiguousarray(queries_xyz, dtype=np.float32)
    lead = q.shape[:-1]
    q_flat = q.reshape(-1, 3)
    nodes = np.ascontiguousarray(node_coords_xyz, dtype=np.float32)
    out = np.empty(q_flat.shape[0], dtype=np.int32)

    if use_native and _BACKEND.available:
        _BACKEND.lib.e_audit_nearest_nodes(
            q_flat.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            ctypes.c_int64(q_flat.shape[0]),
            nodes.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            ctypes.c_int64(nodes.shape[0]),
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        )
        return out.reshape(lead)

    diff = q_flat[:, None, :] - nodes[None, :, :]
    idx: NDArray[np.int32] = np.argmin(np.sum(diff * diff, axis=-1), axis=-1).astype(np.int32)
    return idx.reshape(lead)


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

    t_len, k_team = tp.shape[0], tp.shape[1]
    v = nc.shape[0]
    out = np.empty((t_len, v), dtype=np.float64)

    _BACKEND.lib.e_audit_team_potentials_round(
        nc.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        ctypes.c_int64(v),
        tp.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        ty.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        ta.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        tf.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        ctypes.c_int64(t_len),
        ctypes.c_int32(k_team),
        sm.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        smo.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        sn.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        snr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        sno.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        ctypes.c_double(smoke_radius),
        ctypes.c_double(los_killing_potential),
        ctypes.c_double(acoustic_sigma),
        ctypes.c_double(half_fov_deg),
        out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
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
    pot = np.ascontiguousarray(potentials, dtype=np.float64)
    steps, v = pot.shape
    f_ip = np.ascontiguousarray(fwd_indptr, dtype=np.int32)
    f_idx = np.ascontiguousarray(fwd_indices, dtype=np.int32)
    f_lw = np.ascontiguousarray(fwd_log_w, dtype=np.float64)
    b_ip = np.ascontiguousarray(bwd_indptr, dtype=np.int32)
    b_idx = np.ascontiguousarray(bwd_indices, dtype=np.int32)
    b_lw = np.ascontiguousarray(bwd_log_w, dtype=np.float64)

    pin_ptr = (
        np.ascontiguousarray(pin_nodes_arr, dtype=np.int32).ctypes.data_as(
            ctypes.POINTER(ctypes.c_int32)
        )
        if pin_nodes_arr is not None
        else ctypes.POINTER(ctypes.c_int32)()
    )
    prior_ptr = (
        np.ascontiguousarray(prior_log_prob, dtype=np.float64).ctypes.data_as(
            ctypes.POINTER(ctypes.c_double)
        )
        if prior_log_prob is not None
        else ctypes.POINTER(ctypes.c_double)()
    )
    out_trajs = np.empty((num_samples, steps), dtype=np.int32)
    out_lg = np.empty((steps, v), dtype=np.float64) if return_log_gamma else None
    lg_ptr = (
        out_lg.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
        if out_lg is not None
        else ctypes.POINTER(ctypes.c_double)()
    )

    _BACKEND.lib.e_audit_sb_sample_round(
        f_ip.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        f_idx.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        f_lw.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        b_ip.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        b_idx.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        b_lw.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        pot.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        pin_ptr,
        prior_ptr,
        ctypes.c_int64(steps),
        ctypes.c_int64(v),
        ctypes.c_int64(num_samples),
        ctypes.c_uint64(seed & 0xFFFFFFFFFFFFFFFF),
        out_trajs.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        lg_ptr,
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
    k_cand, steps, _ = et.shape
    out = np.empty(k_cand, dtype=np.float64)

    _BACKEND.lib.e_audit_occluded_align_scores(
        pp.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        py.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        pi.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        et.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        om.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        ctypes.c_int64(k_cand),
        ctypes.c_int64(steps),
        ctypes.c_double(sharpness_deg),
        out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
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
    flat = arr.reshape(-1)
    out = np.empty(flat.shape[0], dtype=np.int32)

    if use_native and _BACKEND.available:
        _BACKEND.lib.e_audit_mu_law_quantize(
            flat.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            ctypes.c_int64(flat.shape[0]),
            ctypes.c_float(max_abs),
            ctypes.c_float(mu),
            ctypes.c_int32(num_bins),
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        )
        return out.reshape(arr.shape)

    safe_max = max(max_abs, 1e-6)
    norm = np.clip(flat / safe_max, -1.0, 1.0)
    companded = np.sign(norm) * np.log1p(mu * np.abs(norm)) / np.log1p(mu)
    idx = np.rint((companded + 1.0) * ((num_bins - 1) * 0.5)).astype(np.int32)
    clipped: NDArray[np.int32] = np.clip(idx, 0, num_bins - 1).reshape(arr.shape)
    return clipped
