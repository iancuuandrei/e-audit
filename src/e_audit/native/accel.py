"""Zero-dependency ctypes bindings for E-AUDIT C++20 + OpenMP kernels with NumPy fallback."""

from __future__ import annotations

import contextlib
import ctypes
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
                lib.e_audit_cusum_batch.argtypes = [
                    ctypes.POINTER(ctypes.c_double),
                    ctypes.c_int64,
                    ctypes.c_int64,
                    ctypes.c_double,
                    ctypes.POINTER(ctypes.c_double),
                    ctypes.POINTER(ctypes.c_double),
                ]
                lib.e_audit_cusum_batch.restype = None

                lib.e_audit_eprocess_batch.argtypes = [
                    ctypes.POINTER(ctypes.c_double),
                    ctypes.c_int64,
                    ctypes.c_int64,
                    ctypes.c_double,
                    ctypes.c_double,
                    ctypes.c_double,
                    ctypes.POINTER(ctypes.c_double),
                ]
                lib.e_audit_eprocess_batch.restype = None

                lib.e_audit_csr_log_step.argtypes = [
                    ctypes.POINTER(ctypes.c_int32),
                    ctypes.POINTER(ctypes.c_int32),
                    ctypes.POINTER(ctypes.c_double),
                    ctypes.POINTER(ctypes.c_double),
                    ctypes.c_int64,
                    ctypes.POINTER(ctypes.c_double),
                ]
                lib.e_audit_csr_log_step.restype = None

                lib.e_audit_mu_law_quantize.argtypes = [
                    ctypes.POINTER(ctypes.c_float),
                    ctypes.c_int64,
                    ctypes.c_float,
                    ctypes.c_float,
                    ctypes.c_int32,
                    ctypes.POINTER(ctypes.c_int32),
                ]
                lib.e_audit_mu_law_quantize.restype = None
                self._lib = lib
            except OSError:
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
    max_log = np.maximum(0.0, np.max(cum_log, axis=1))
    return np.asarray(max_log, dtype=np.float64)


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
        if m <= neg_inf * 0.5:
            out[i] = neg_inf
        else:
            out[i] = m + float(np.log(np.sum(np.exp(vals - m))))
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
