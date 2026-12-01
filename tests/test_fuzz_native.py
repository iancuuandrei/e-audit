"""Adversarial fuzz & edge-case tests for all 16 E-AUDIT C++20 native kernels and wrappers."""

from __future__ import annotations

import ctypes
import math

import numpy as np
import pytest

from e_audit.native.accel import (
    _BACKEND,
    csr_log_transition_step,
    cusum_batch,
    dma_multimodal_scores_native,
    eprocess_max_log_wealth,
    kinetic_ctmc_step_native,
    mixture_and_esr_batch,
    mu_law_quantize_np,
    native_available,
    nav_apsp_native,
    nav_build_transitions,
    nearest_nodes_batch,
    occluded_align_scores_native,
    pmbm_exact5_batch,
    sb_rabiner_sample_round_native,
    sb_sample_round_native,
    team_potentials_pvs_round_native,
    team_potentials_round_native,
)


def _null(ctype: type[ctypes._SimpleCData]) -> ctypes._Pointer[ctypes._SimpleCData]:
    return ctypes.POINTER(ctype)()


def test_direct_c_abi_null_and_negative_size_guards_all_16_kernels() -> None:
    """Directly invoke all 16 extern 'C' kernels with NULL pointers and zero/negative sizes."""
    assert native_available(), "Native library must be built for C ABI fuzz test"
    lib = _BACKEND.lib
    nf64 = _null(ctypes.c_double)
    nf32 = _null(ctypes.c_float)
    ni32 = _null(ctypes.c_int32)
    nu8 = _null(ctypes.c_uint8)
    nu64 = _null(ctypes.c_uint64)

    out_f64 = np.full(8, 123.0, dtype=np.float64)
    out_f32 = np.full(8, 123.0, dtype=np.float32)
    out_i32 = np.full(8, 123, dtype=np.int32)
    pf64 = out_f64.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
    pf32 = out_f32.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
    pi32 = out_i32.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))

    # 1. e_audit_cusum_batch
    lib.e_audit_cusum_batch(nf64, 0, 0, 0.1, nf64, nf64)
    lib.e_audit_cusum_batch(nf64, -5, -3, float("nan"), pf64, nf64)
    lib.e_audit_cusum_batch(nf64, 4, 0, 0.1, pf64, nf64)
    assert np.all(out_f64[:4] == 0.0)

    # 2. e_audit_eprocess_batch
    lib.e_audit_eprocess_batch(nf64, 0, 0, 0.5, 1.0, 0.0, nf64)
    lib.e_audit_eprocess_batch(nf64, -2, 5, float("nan"), float("inf"), float("-inf"), pf64)
    lib.e_audit_eprocess_batch(nf64, 4, 3, 0.5, 1.0, 0.0, pf64)
    assert np.all(out_f64[:4] == 0.0)

    # 3. e_audit_mixture_and_esr
    lib.e_audit_mixture_and_esr(nf64, 0, 0, nf64, nf64, 0, nf64, nf64)
    lib.e_audit_mixture_and_esr(nf64, -1, 5, nf64, nf64, -4, pf64, pf64)
    lib.e_audit_mixture_and_esr(nf64, 3, 2, nf64, nf64, 0, pf64, nf64)
    assert np.all(out_f64[:3] == 0.0)

    # 4. e_audit_csr_log_step
    lib.e_audit_csr_log_step(ni32, ni32, nf64, nf64, 0, nf64)
    lib.e_audit_csr_log_step(ni32, ni32, nf64, nf64, -3, pf64)
    lib.e_audit_csr_log_step(ni32, ni32, nf64, nf64, 4, pf64)
    assert np.all(np.isfinite(out_f64[:4]))

    # 5. e_audit_nav_build_transitions
    lib.e_audit_nav_build_transitions(ni32, ni32, nf32, 0, 0, 0.35, 180.0, nf64, pi32, ni32, nf64)
    lib.e_audit_nav_build_transitions(ni32, ni32, nf32, -2, -5, 0.35, 0.0, nf64, ni32, ni32, nf64)
    lib.e_audit_nav_build_transitions(
        ni32, ni32, nf32, 3, 2, float("nan"), -1.0, pf64, pi32, pi32, pf64
    )
    assert np.all(out_i32[:4] == 0)

    # 6. e_audit_nearest_nodes
    lib.e_audit_nearest_nodes(nf32, 0, nf32, 0, ni32)
    lib.e_audit_nearest_nodes(nf32, -3, nf32, -1, pi32)
    lib.e_audit_nearest_nodes(nf32, 4, nf32, 0, pi32)
    assert np.all(out_i32[:4] == 0)

    # 7. e_audit_team_potentials_round
    lib.e_audit_team_potentials_round(
        nf32, 0, nf32, nf32, nu8, nf32, 0, 0, nf32, ni32, nf32, nf32, ni32,
        144.0, 6.0, 220.0, 53.13, nf64,
    )
    lib.e_audit_team_potentials_round(
        nf32, 2, nf32, nf32, nu8, nf32, 2, -3, nf32, ni32, nf32, nf32, ni32,
        -1.0, float("nan"), 0.0, float("inf"), pf64,
    )
    assert np.all(out_f64[:4] == 0.0)

    # 8. e_audit_sb_sample_round
    lib.e_audit_sb_sample_round(
        ni32, ni32, nf64, ni32, ni32, nf64, nf64, ni32, nf64, 0, 0, 0, 42, ni32, nf64,
    )
    lib.e_audit_sb_sample_round(
        ni32, ni32, nf64, ni32, ni32, nf64, nf64, ni32, nf64, 2, 2, 2, 42, pi32, pf64,
    )
    assert np.all(np.isfinite(out_f64[:4]))

    # 9. e_audit_occluded_align_scores
    lib.e_audit_occluded_align_scores(nf32, nf32, nf32, nf32, nu8, 0, 0, 12.0, nf64)
    lib.e_audit_occluded_align_scores(nf32, nf32, nf32, nf32, nu8, 4, -2, 0.0, pf64)
    assert np.all(out_f64[:4] == 0.0)

    # 10. e_audit_mu_law_quantize
    lib.e_audit_mu_law_quantize(nf32, 0, 45.0, 255.0, 256, ni32)
    lib.e_audit_mu_law_quantize(nf32, -4, -1.0, -5.0, 0, pi32)
    lib.e_audit_mu_law_quantize(nf32, 4, 0.0, 0.0, 1, pi32)
    assert np.all(out_i32[:4] == 0)

    # 11. e_audit_sb_rabiner_sample_round
    log_z = ctypes.c_double(99.0)
    lib.e_audit_sb_rabiner_sample_round(
        ni32, ni32, nf64, ni32, ni32, nf64, nf64, ni32, nf64,
        0, 0, 0, 0, 42, ni32, nf64, ctypes.byref(log_z),
    )
    assert log_z.value == 0.0
    lib.e_audit_sb_rabiner_sample_round(
        ni32, ni32, nf64, ni32, ni32, nf64, nf64, ni32, nf64,
        2, 2, -4, 1, 42, pi32, pf64, ctypes.byref(log_z),
    )
    assert np.all(np.isfinite(out_f64[:4])) and math.isfinite(log_z.value)

    # 12. e_audit_pmbm_exact5 (n outside 1..5 and null inputs)
    lib.e_audit_pmbm_exact5(nf64, 0, 3, nf64)
    lib.e_audit_pmbm_exact5(nf64, 2, 0, pf64)
    lib.e_audit_pmbm_exact5(nf64, 2, 6, pf64)
    lib.e_audit_pmbm_exact5(nf64, -1, 3, pf64)
    lib.e_audit_pmbm_exact5(nf64, 2, 2, pf64)
    assert np.allclose(out_f64[:8], 0.5)

    # 13. e_audit_team_potentials_pvs_round
    lib.e_audit_team_potentials_pvs_round(
        nf32, 0, nu64, nu8, 0, ni32, nf32, nf32, nf32, nf32, nu8, nf32,
        0, 0, nf32, ni32, nf32, ni32, nf32, nf32, ni32, ni32,
        144.0, 120.0, 1.6, 6.0, 220.0, 53.13, 37.0, nf64,
    )
    lib.e_audit_team_potentials_pvs_round(
        nf32, 2, nu64, nu8, -1, ni32, nf32, nf32, nf32, nf32, nu8, nf32,
        2, -2, nf32, ni32, nf32, ni32, nf32, nf32, ni32, ni32,
        -1.0, -1.0, float("nan"), float("inf"), 0.0, float("nan"), 95.0, pf64,
    )
    assert np.all(out_f64[:4] == 0.0)

    # 14. e_audit_nav_apsp
    lib.e_audit_nav_apsp(ni32, ni32, nf32, 0, nf32, ni32)
    lib.e_audit_nav_apsp(ni32, ni32, nf32, -2, pf32, pi32)
    lib.e_audit_nav_apsp(ni32, ni32, nf32, 2, pf32, pi32)
    assert out_f32[0] == 0.0 and out_f32[3] == 0.0

    # 15. e_audit_kinetic_ctmc_step
    lib.e_audit_kinetic_ctmc_step(ni32, ni32, nf64, nf64, 0, 1.5, 5, nf64)
    lib.e_audit_kinetic_ctmc_step(ni32, ni32, nf64, nf64, -3, -5.0, -2, pf64)
    lib.e_audit_kinetic_ctmc_step(ni32, ni32, nf64, nf64, 4, float("nan"), -1, pf64)
    assert np.allclose(out_f64[:4], 0.25)

    # 16. e_audit_dma_multimodal_scores
    lib.e_audit_dma_multimodal_scores(
        nf32, ni32, nf32, nf32, nf32, nf32, nf32, nf32, 0,
        nf32, ni32, nu8, 0, 0, 1.0, 12.0, nf64,
    )
    lib.e_audit_dma_multimodal_scores(
        nf32, ni32, nf32, nf32, nf32, nf32, nf32, nf32, -5,
        nf32, ni32, nu8, 2, -3, float("nan"), 0.0, pf64,
    )
    assert np.all(out_f64[:8] == 0.0)


def test_fuzz_cusum_eprocess_and_mixture_esr_nan_inf_overflow_and_empty() -> None:
    """Test CUSUM, Ville E-Process, and Mixture+eSR on NaN, Inf, overflow, empty, non-contig."""
    # Empty shapes (0, T) and (B, 0) in both native and NumPy fallback
    for shape in ((0, 5), (4, 0), (0, 0)):
        empty = np.zeros(shape, dtype=np.float64)
        for native in (True, False):
            m, tr = cusum_batch(empty, 0.1, return_trajectory=True, use_native=native)
            assert m.shape == (shape[0],) and tr is not None and tr.shape == shape
            ep = eprocess_max_log_wealth(empty, use_native=native)
            assert ep.shape == (shape[0],) and np.all(ep == 0.0)
            mix, esr = mixture_and_esr_batch(empty, use_native=native)
            assert mix.shape == (shape[0],) and esr.shape == (shape[0],)
            assert np.all(mix == 0.0) and np.all(esr == 0.0)

    # Adversarial NaN, +/-Inf, 1e308, and non-contiguous transpose view
    raw = np.array(
        [
            [np.nan, np.inf, -np.inf, 1e308, -1e308, 0.5],
            [1e200, 1e200, 1e200, 0.0, np.nan, -5.0],
            [np.inf, 0.0, np.inf, 0.0, -10.0, 2.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        ],
        dtype=np.float64,
    )
    non_contig = np.asfortranarray(raw)
    assert not non_contig.flags["C_CONTIGUOUS"]

    m_cpp, t_cpp = cusum_batch(
        non_contig, drift=float("nan"), return_trajectory=True, use_native=True
    )
    m_py, t_py = cusum_batch(
        non_contig, drift=float("nan"), return_trajectory=True, use_native=False
    )
    assert np.all(np.isfinite(m_cpp)) and t_cpp is not None and np.all(np.isfinite(t_cpp))
    assert np.allclose(m_cpp, m_py, rtol=1e-12, atol=1e-12)
    assert t_py is not None and np.allclose(t_cpp, t_py, rtol=1e-12, atol=1e-12)

    ep_cpp = eprocess_max_log_wealth(
        non_contig, eta=0.8, gamma=1.0, psi=0.05, use_native=True
    )
    ep_py = eprocess_max_log_wealth(
        non_contig, eta=0.8, gamma=1.0, psi=0.05, use_native=False
    )
    assert np.all(np.isfinite(ep_cpp)) and np.all(ep_cpp >= 0.0)
    assert np.allclose(ep_cpp, ep_py, rtol=1e-10, atol=1e-10)

    # Specifically verify e-Shiryaev-Roberts does NOT overflow to inf or produce inf*0=NaN!
    mix_cpp, esr_cpp = mixture_and_esr_batch(non_contig, use_native=True)
    mix_py, esr_py = mixture_and_esr_batch(non_contig, use_native=False)
    assert np.all(np.isfinite(mix_cpp)) and np.all(np.isfinite(esr_cpp))
    assert np.all(mix_cpp >= 0.0) and np.all(esr_cpp >= 0.0)
    assert np.allclose(mix_cpp, mix_py, rtol=1e-10, atol=1e-10)
    assert np.allclose(esr_cpp, esr_py, rtol=1e-10, atol=1e-10)

    with pytest.raises(ValueError):
        cusum_batch(np.zeros(4), 0.1)
    with pytest.raises(ValueError):
        eprocess_max_log_wealth(np.zeros(4))
    with pytest.raises(ValueError):
        mixture_and_esr_batch(np.zeros((2, 3)), toggle_grid=())


def test_fuzz_csr_nav_build_apsp_and_nearest_nodes() -> None:
    """Test CSR log step, nav_build_transitions, nav_apsp, and nearest_nodes on corrupt inputs."""
    # Empty 0-node and 0-edge graphs
    for native in (True, False):
        out0 = csr_log_transition_step(
            np.array([0], dtype=np.int32),
            np.empty(0, dtype=np.int32),
            np.empty(0, dtype=np.float64),
            np.empty(0, dtype=np.float64),
            use_native=native,
        )
        assert out0.shape == (0,)

        flw, bip, bidx, blw = nav_build_transitions(
            np.array([0, 0, 0], dtype=np.int32),
            np.empty(0, dtype=np.int32),
            np.empty(0, dtype=np.float32),
            use_native=native,
        )
        assert flw.shape == (0,) and bip.shape == (3,) and np.all(bip == 0)
        assert bidx.shape == (0,) and blw.shape == (0,)

        dm0, hm0 = nav_apsp_native(
            np.array([0], dtype=np.int32),
            np.empty(0, dtype=np.int32),
            np.empty(0, dtype=np.float32),
            use_native=native,
        )
        assert dm0.shape == (0, 0) and hm0 is not None and hm0.shape == (0, 0)

        nn_empty_q = nearest_nodes_batch(
            np.empty((0, 3), dtype=np.float32),
            np.ones((3, 3), dtype=np.float32),
            use_native=native,
        )
        assert nn_empty_q.shape == (0,)
        nn_empty_n = nearest_nodes_batch(
            np.ones((4, 3), dtype=np.float32),
            np.empty((0, 3), dtype=np.float32),
            use_native=native,
        )
        assert nn_empty_n.shape == (4,) and np.all(nn_empty_n == 0)

    # Corrupt CSR: negative indptr, OOB indptr > E, overlapping rows, OOB indices, bad weights
    bad_ip = np.array([-3, 2, 999, 1, 5], dtype=np.int32)
    bad_idx = np.array([-1, 0, 999, 2, 1], dtype=np.int32)
    bad_lw = np.array([np.nan, -0.5, np.inf, -np.inf, 0.0], dtype=np.float64)
    bad_ls = np.array([0.0, np.nan, np.inf, -np.inf], dtype=np.float64)
    s_cpp = csr_log_transition_step(bad_ip, bad_idx, bad_lw, bad_ls, use_native=True)
    s_py = csr_log_transition_step(bad_ip, bad_idx, bad_lw, bad_ls, use_native=False)
    assert np.all(np.isfinite(s_cpp)) and np.allclose(s_cpp, s_py, atol=1e-12)

    bad_dists = np.array([-50.0, np.nan, np.inf, -np.inf, 128.0], dtype=np.float32)
    flw_c, bip_c, bidx_c, blw_c = nav_build_transitions(
        bad_ip, bad_idx, bad_dists, stay_prob=-2.0, step_scale_units=0.0, use_native=True
    )
    flw_p, bip_p, bidx_p, blw_p = nav_build_transitions(
        bad_ip, bad_idx, bad_dists, stay_prob=-2.0, step_scale_units=0.0, use_native=False
    )
    assert np.all(np.isfinite(flw_c)) and np.all(np.isfinite(blw_c))
    assert int(bip_c[-1]) <= bad_idx.shape[0]
    assert np.allclose(flw_c, flw_p, atol=1e-12)
    assert np.array_equal(bip_c, bip_p) and np.array_equal(bidx_c, bidx_p)
    assert np.allclose(blw_c, blw_p, atol=1e-12)

    # APSP with negative weight cycle MUST NOT infinite-loop and must match fallback
    cyc_ip = np.array([0, 2, 4, 5], dtype=np.int32)
    cyc_idx = np.array([1, 99, 0, -5, 1], dtype=np.int32)
    cyc_d = np.array([-10.0, 5.0, -10.0, np.nan, 25.0], dtype=np.float32)
    dm_c, hm_c = nav_apsp_native(cyc_ip, cyc_idx, cyc_d, use_native=True)
    dm_p, hm_p = nav_apsp_native(cyc_ip, cyc_idx, cyc_d, use_native=False)
    assert np.array_equal(dm_c, dm_p)
    assert hm_c is not None and hm_p is not None and np.array_equal(hm_c, hm_p)
    assert float(dm_c[2, 1]) == 25.0 and float(dm_c[0, 1]) == float("inf")

    # Nearest nodes with huge 1e38 coords & NaNs (would overflow float32 squared distance!)
    q_adv = np.array(
        [[np.nan, 0.0, 0.0], [1e38, 1e38, 1e38], [-1e38, 0.0, 0.0], [np.inf, 0.0, 0.0]],
        dtype=np.float32,
    )
    n_adv = np.array(
        [[np.nan, np.nan, np.nan], [-1e38, 0.0, 0.0], [1e38, 1e38, 1e38]],
        dtype=np.float32,
    )
    nn_c = nearest_nodes_batch(q_adv[::1], n_adv, use_native=True)
    nn_p = nearest_nodes_batch(q_adv[::1], n_adv, use_native=False)
    assert np.array_equal(nn_c, nn_p)
    assert nn_c[1] == 2 and nn_c[2] == 1


def test_fuzz_sb_log_and_rabiner_and_gc_safety() -> None:
    """Test log-domain SB & Rabiner SB under degenerate/NaN/Inf/OOB inputs & non-contiguous GC."""
    v, steps = 6, 8
    # Corrupt graph with OOB indices, zero/negative/NaN/Inf weights
    f_ip = np.array([0, 2, 4, 6, 8, 10, 999], dtype=np.int32)
    f_idx = np.array([0, -1, 1, 99, 2, 3, 3, 4, 4, 5], dtype=np.int32)
    f_lw = np.array(
        [-0.5, np.nan, np.inf, -np.inf, 0.0, -1.0, -0.2, -0.3, -0.1, -0.4], dtype=np.float64
    )
    f_w = np.array([0.0, -1.0, np.nan, np.inf, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)

    pot_bad = np.full((steps, v), np.nan, dtype=np.float64)
    pot_bad[0, 0] = np.inf
    pot_bad[1, :] = -np.inf
    pot_bad[2, :] = 1e300

    # Non-contiguous & wrong-dtype pin_nodes_arr and prior arrays (GC use-after-free stress!)
    pin_src = np.array([999, -5, 0, 1, 6, -1, 100, 2] * 2, dtype=np.int64)[::2]
    prior_src = np.array([np.nan, -1.0, 0.0, np.inf, -np.inf, 0.0] * 2, dtype=np.float32)[::2]
    assert not pin_src.flags["C_CONTIGUOUS"]
    assert not prior_src.flags["C_CONTIGUOUS"]

    # Log-domain SB
    res_log = sb_sample_round_native(
        f_ip, f_idx, f_lw, f_ip, f_idx, f_lw, pot_bad,
        pin_nodes_arr=pin_src,  # type: ignore[arg-type]
        prior_log_prob=prior_src,  # type: ignore[arg-type]
        num_samples=32, seed=123, return_log_gamma=True,
    )
    assert res_log is not None
    trajs_l, lg = res_log
    assert trajs_l.shape == (32, steps)
    assert np.all((trajs_l >= 0) & (trajs_l < v))
    assert lg is not None and np.all(np.isfinite(lg))

    # Rabiner SB (both smoothed and causal, all-zero/NaN prior & weights)
    for causal in (False, True):
        res_rab = sb_rabiner_sample_round_native(
            f_ip, f_idx, f_w, f_ip, f_idx, f_w, pot_bad,
            pin_nodes_arr=pin_src,  # type: ignore[arg-type]
            prior_prob=prior_src,  # type: ignore[arg-type]
            num_samples=32, causal_only=causal, seed=456, return_gamma=True,
        )
        assert res_rab is not None
        trajs_r, gamma, log_z = res_rab
        assert trajs_r.shape == (32, steps)
        assert np.all((trajs_r >= 0) & (trajs_r < v))
        assert gamma is not None and np.all(np.isfinite(gamma)) and np.all(gamma >= 0.0)
        assert np.allclose(gamma.sum(axis=1), 1.0, atol=1e-9)
        assert math.isfinite(log_z)

    # Empty steps=0, v=0, num_samples=0
    res_empty = sb_rabiner_sample_round_native(
        np.array([0], dtype=np.int32),
        np.empty(0, dtype=np.int32),
        np.empty(0, dtype=np.float64),
        np.array([0], dtype=np.int32),
        np.empty(0, dtype=np.int32),
        np.empty(0, dtype=np.float64),
        np.empty((0, 0), dtype=np.float64),
        num_samples=0,
    )
    assert res_empty is not None and res_empty[0].shape == (0, 0) and res_empty[2] == 0.0


def test_fuzz_pmbm_exact5_and_kinetic_ctmc_and_mu_law() -> None:
    """Test PMBM exact5, Kinetic CTMC, and mu-law quantization under NaN/Inf/extreme inputs."""
    # PMBM exact5: empty batch, NaN, -Inf, +Inf, extreme 1e308, all n in 1..5
    for n in (1, 2, 3, 4, 5):
        empty_m = pmbm_exact5_batch(np.empty((0, n, n), dtype=np.float64))
        assert empty_m is not None and empty_m.shape == (0, n, n)

        adv = np.zeros((5, n, n), dtype=np.float64)
        adv[0] = np.nan
        adv[1] = -np.inf
        adv[2] = np.inf
        adv[3] = 1e308
        adv[4, 0, 0] = np.inf
        if n > 1:
            adv[4, 0, 1] = np.nan
            adv[4, 1, 0] = -np.inf
        out = pmbm_exact5_batch(adv)
        assert out is not None
        assert np.all(np.isfinite(out)) and np.all(out >= 0.0)
        assert np.allclose(out.sum(axis=-1), 1.0, atol=1e-10)
        assert np.allclose(out.sum(axis=-2), 1.0, atol=1e-10)

    with pytest.raises(ValueError):
        pmbm_exact5_batch(np.zeros((2, 6, 6), dtype=np.float64))
    with pytest.raises(ValueError):
        pmbm_exact5_batch(np.zeros((2, 0, 0), dtype=np.float64))

    # Kinetic CTMC: gamma_dt < 0 / 0 / NaN / Inf / 1e6, order_p < 0, NaN/neg states & OOB edges
    ip = np.array([0, 2, 4, 6, 99], dtype=np.int32)
    idx = np.array([0, 1, 1, 2, 2, -5], dtype=np.int32)
    pw = np.array([0.5, 0.5, np.nan, -1.0, np.inf, 0.5], dtype=np.float64)
    st_bad = np.array([np.nan, -2.0, np.inf, 0.0], dtype=np.float64)
    for gdt in (-5.0, 0.0, float("nan"), float("inf"), 1e6, 1.5):
        for order_p in (-3, 0, 5, 25):
            c_out = kinetic_ctmc_step_native(
                ip, idx, pw, st_bad, gamma_dt=gdt, order_p=order_p, use_native=True
            )
            p_out = kinetic_ctmc_step_native(
                ip, idx, pw, st_bad, gamma_dt=gdt, order_p=order_p, use_native=False
            )
            assert np.all(np.isfinite(c_out)) and np.all(c_out >= 0.0)
            assert abs(float(np.sum(c_out)) - 1.0) < 1e-10
            assert np.allclose(c_out, p_out, atol=1e-10)

    # Empty CTMC
    assert kinetic_ctmc_step_native(
        np.array([0], dtype=np.int32),
        np.empty(0, dtype=np.int32),
        np.empty(0, dtype=np.float64),
        np.empty(0, dtype=np.float64),
        use_native=True,
    ).shape == (0,)

    # Mu-law quantization: NaN, +/-Inf, mu=0, mu=-5, max_abs=0, num_bins<=1, empty
    vals = np.array([np.nan, np.inf, -np.inf, -1e20, 0.0, 1e20, 12.5], dtype=np.float32)
    configs = ((45.0, 255.0, 256), (0.0, 0.0, 256), (-1.0, -5.0, 16), (10.0, 50.0, 1))
    for max_abs, mu, nbins in configs:
        q_c = mu_law_quantize_np(vals, max_abs=max_abs, mu=mu, num_bins=nbins, use_native=True)
        q_p = mu_law_quantize_np(vals, max_abs=max_abs, mu=mu, num_bins=nbins, use_native=False)
        assert np.array_equal(q_c, q_p)
        assert np.all((q_c >= 0) & (q_c < max(1, nbins)))
    assert mu_law_quantize_np(np.empty((0, 4), dtype=np.float32), use_native=True).shape == (0, 4)


def test_fuzz_potentials_occluded_align_and_dma_multimodal() -> None:
    """Test team potentials (standard & PVS), occluded align, and 4-ch DMA on adversarial data."""
    t_len, v, k_team = 6, 10, 4
    nc = np.full((v, 3), 100.0, dtype=np.float32)
    nc[0] = [np.nan, np.inf, -np.inf]
    tp = np.zeros((t_len, k_team, 3), dtype=np.float32)
    tp[0, 0] = [np.nan, 0.0, 0.0]
    ty = np.full((t_len, k_team), np.nan, dtype=np.float32)
    ty[:, 1] = 0.0
    tpi = np.full((t_len, k_team), np.inf, dtype=np.float32)
    tpi[:, 1] = 0.0
    td = np.full((t_len, k_team), np.nan, dtype=np.float32)
    ta = np.ones((t_len, k_team), dtype=np.bool_)
    tf = np.full((t_len, k_team), np.nan, dtype=np.float32)
    tn = np.full((t_len, k_team), 999, dtype=np.int32)
    tn[:, 1] = -5

    sm = np.array([[np.nan, 0.0, 0.0], [50.0, 0.0, 0.0]], dtype=np.float32)
    smo_oob = np.array([-10, 0, 1, 999, 2, 1, 500], dtype=np.int32)
    he = np.array([[np.inf, 0.0, 0.0]], dtype=np.float32)
    heo_oob = np.array([-1, 0, 50, 1, 1, 1, 99], dtype=np.int32)
    sn = np.array([[np.nan, 0.0, 0.0], [50.0, 50.0, 0.0]], dtype=np.float32)
    snr = np.array([np.nan, -100.0], dtype=np.float32)
    sn_nodes = np.array([-5, 999], dtype=np.int32)
    sno_oob = np.array([-2, 1, 999, 2, 2, 2, 100], dtype=np.int32)

    pot1 = team_potentials_round_native(
        nc, tp, ty, ta, tf, sm, smo_oob, sn, snr, sno_oob,
        smoke_radius=-5.0, los_killing_potential=float("nan"),
        acoustic_sigma=0.0, half_fov_deg=float("nan"),
    )
    assert pot1 is not None and pot1.shape == (t_len, v) and np.all(np.isfinite(pot1))

    pvs_bits = np.full((v, 1), np.uint64(0xFFFFFFFFFFFFFFFF), dtype=np.uint64)
    pvs_frac = np.full((v, v), 128, dtype=np.uint8)
    pot2 = team_potentials_pvs_round_native(
        nc, tn, tp, ty, tpi, td, ta, tf, sm, smo_oob, sn, snr, sno_oob,
        pvs_any_bits=pvs_bits, pvs_frac_u8=pvs_frac,
        he_xyz=he, he_offsets=heo_oob, sound_nodes=sn_nodes,
        smoke_radius=144.0, he_hole_radius=-10.0, wall_audio_atten=float("nan"),
        los_killing_potential=6.0, acoustic_sigma=0.0, half_hfov_deg=53.13, half_vfov_deg=90.0,
    )
    assert pot2 is not None and pot2.shape == (t_len, v) and np.all(np.isfinite(pot2))

    # Empty T=0 / V=0
    pot_empty = team_potentials_round_native(
        np.empty((0, 3), dtype=np.float32),
        np.empty((0, 2, 3), dtype=np.float32),
        np.empty((0, 2), dtype=np.float32),
        np.empty((0, 2), dtype=np.bool_),
        np.empty((0, 2), dtype=np.float32),
        np.empty((0, 3), dtype=np.float32),
        np.zeros(1, dtype=np.int32),
        np.empty((0, 3), dtype=np.float32),
        np.empty(0, dtype=np.float32),
        np.zeros(1, dtype=np.int32),
    )
    assert pot_empty is not None and pot_empty.shape == (0, 0)

    # Occluded alignment scores: NaN/Inf yaw/pitch/pos/enemy + sharpness_deg=0 + empty
    k_cand = 5
    p_pos = np.zeros((t_len, 3), dtype=np.float32)
    p_pos[0, 0] = np.nan
    p_yaw = np.full(t_len, np.nan, dtype=np.float32)
    p_yaw[1] = 0.0
    p_pitch = np.zeros(t_len, dtype=np.float32)
    p_pitch[2] = np.inf
    e_trajs = np.full((k_cand, t_len, 3), 200.0, dtype=np.float32)
    e_trajs[0, 1] = [np.nan, np.inf, -np.inf]
    occ = np.ones(t_len, dtype=np.bool_)

    sc = occluded_align_scores_native(
        p_pos, p_yaw, p_pitch, e_trajs, occ, sharpness_deg=0.0
    )
    assert sc is not None and sc.shape == (k_cand,) and np.all(np.isfinite(sc))
    # NaN yaw/pitch must NOT give fake alignment score for candidate 0 (step 1 is NaN enemy too)
    assert sc[0] == 0.0

    sc_empty = occluded_align_scores_native(
        np.empty((0, 3), dtype=np.float32),
        np.empty(0, dtype=np.float32),
        np.empty(0, dtype=np.float32),
        np.empty((3, 0, 3), dtype=np.float32),
        np.empty(0, dtype=np.bool_),
    )
    assert sc_empty is not None and sc_empty.shape == (3,) and np.all(sc_empty == 0.0)

    # 4-Channel DMA multimodal scorer: OOB nodes, negative/NaN APSP, NaN site_affinity, NaN vuln/vel
    p_nodes = np.array([-5, 0, 999, 2, 1, 100], dtype=np.int32)
    p_vel = np.array([np.nan, -10.0, np.inf, 50.0, 200.0, 0.0], dtype=np.float32)
    p_vuln = np.array([np.nan, 1.0, 0.0, np.inf, -np.inf, 0.5], dtype=np.float32)
    e_nodes = np.full((k_cand, t_len), 999, dtype=np.int32)
    e_nodes[:, 1] = 1
    e_nodes[:, 3] = -2
    sa = np.full(v, np.nan, dtype=np.float32)
    sa[0] = 1.0
    sa[1] = -1.0
    apsp = np.full((v, v), -500.0, dtype=np.float32)
    apsp[0, 1] = np.nan

    dma = dma_multimodal_scores_native(
        p_pos, p_nodes, p_vel, p_yaw, p_pitch, p_vuln, e_trajs, e_nodes, occ,
        site_affinity=sa, apsp_dist=apsp, num_nodes=v,
        side_sign=float("nan"), sharpness_deg=0.0,
    )
    assert dma is not None and dma.shape == (k_cand, 4) and np.all(np.isfinite(dma))

    # Also test apsp_dist without site_affinity and num_nodes=0 (infers V from apsp_dist)
    dma2 = dma_multimodal_scores_native(
        np.zeros((t_len, 3), dtype=np.float32),
        np.zeros(t_len, dtype=np.int32),
        np.zeros(t_len, dtype=np.float32),
        np.zeros(t_len, dtype=np.float32),
        np.zeros(t_len, dtype=np.float32),
        np.zeros(t_len, dtype=np.float32),
        np.ones((2, t_len, 3), dtype=np.float32) * 100.0,
        np.ones((2, t_len), dtype=np.int32),
        occ,
        site_affinity=None,
        apsp_dist=np.full((v, v), 300.0, dtype=np.float32),
        num_nodes=0,
    )
    assert dma2 is not None and dma2.shape == (2, 4) and np.all(np.isfinite(dma2))
