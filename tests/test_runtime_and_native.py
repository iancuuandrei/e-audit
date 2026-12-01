"""Tests for atomic RNG-exact checkpoints and C++20 + OpenMP native vs NumPy parity."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from e_audit.config import MODEL_PRESETS
from e_audit.models.schrodinger_bridge import NavMeshSchrodingerBridge
from e_audit.models.scorer import NeuralOccludedActionScorer, occluded_crosshair_alignment_score
from e_audit.native.accel import (
    csr_log_transition_step,
    cusum_batch,
    eprocess_max_log_wealth,
    mixture_and_esr_batch,
    mu_law_quantize_np,
    native_available,
    nav_build_transitions,
    nearest_nodes_batch,
    occluded_align_scores_native,
    sb_sample_round_native,
)
from e_audit.physics.navmesh import build_grid_navgraph
from e_audit.physics.sensor_envelope import PhysicalSensorEnvelope
from e_audit.runtime.checkpointing import (
    CheckpointDigestMismatchError,
    ConfigMismatchError,
    load_verified_checkpoint,
    save_atomic_checkpoint,
)


def test_atomic_checkpoint_roundtrip_and_tamper_detection(tmp_path: Path) -> None:
    cfg = MODEL_PRESETS["tiny"]
    model = NeuralOccludedActionScorer(cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    ckpt = tmp_path / "step_10.pt"

    torch.manual_seed(42)
    save_atomic_checkpoint(ckpt, model=model, optimizer=opt, cfg=cfg, step=10, epoch=1)
    expected_draw = torch.randn(4)

    with torch.no_grad():
        for p in model.parameters():
            p.zero_()
    torch.manual_seed(999)

    loaded = load_verified_checkpoint(ckpt, model=model, optimizer=opt, cfg=cfg)
    assert loaded["step"] == 10
    assert torch.allclose(torch.randn(4), expected_draw)

    with pytest.raises(ConfigMismatchError):
        load_verified_checkpoint(ckpt, model=model, cfg=MODEL_PRESETS["fast_1m"])

    raw = bytearray(ckpt.read_bytes())
    raw[-1] ^= 0xFF
    ckpt.write_bytes(bytes(raw))
    with pytest.raises(CheckpointDigestMismatchError):
        load_verified_checkpoint(ckpt, model=model, cfg=cfg)


def test_native_cpp_matches_numpy_reference_bit_closely() -> None:
    rng = np.random.default_rng(19)
    llr = rng.normal(0.05, 0.5, size=(64, 128)).astype(np.float64)

    m_py, t_py = cusum_batch(llr, drift=0.1, return_trajectory=True, use_native=False)
    m_cpp, t_cpp = cusum_batch(llr, drift=0.1, return_trajectory=True, use_native=True)
    assert np.allclose(m_py, m_cpp, atol=1e-10)
    assert t_py is not None and t_cpp is not None
    assert np.allclose(t_py, t_cpp, atol=1e-10)

    e_py = eprocess_max_log_wealth(llr, eta=0.8, gamma=1.0, psi=0.05, use_native=False)
    e_cpp = eprocess_max_log_wealth(llr, eta=0.8, gamma=1.0, psi=0.05, use_native=True)
    assert np.allclose(e_py, e_cpp, atol=1e-10)

    # Sparse CSR NavMesh log-domain transition parity
    graph = build_grid_navgraph(10, 10)
    log_w = graph.build_log_transition_weights()
    log_s = rng.normal(-4.0, 1.0, size=graph.num_nodes).astype(np.float64)
    s_py = csr_log_transition_step(graph.indptr, graph.indices, log_w, log_s, use_native=False)
    s_cpp = csr_log_transition_step(graph.indptr, graph.indices, log_w, log_s, use_native=True)
    assert np.allclose(s_py, s_cpp, atol=1e-10)

    vals = rng.uniform(-50.0, 50.0, size=(128, 8)).astype(np.float32)
    q_py = mu_law_quantize_np(vals, use_native=False)
    q_cpp = mu_law_quantize_np(vals, use_native=True)
    assert np.array_equal(q_py, q_cpp)

    # Sparse-Toggle Mixture + e-Shiryaev-Roberts parity
    ev = np.exp(rng.normal(0.0, 0.35, size=(64, 30))).astype(np.float64)
    mix_py, esr_py = mixture_and_esr_batch(ev, use_native=False)
    mix_cpp, esr_cpp = mixture_and_esr_batch(ev, use_native=True)
    assert np.allclose(mix_py, mix_cpp, atol=1e-10)
    assert np.allclose(esr_py, esr_cpp, atol=1e-9)

    # NavMesh transition builder + nearest nodes parity
    f_py, bip_py, bidx_py, blw_py = nav_build_transitions(
        graph.indptr, graph.indices, graph.edge_dists, use_native=False
    )
    f_cpp, bip_cpp, bidx_cpp, blw_cpp = nav_build_transitions(
        graph.indptr, graph.indices, graph.edge_dists, use_native=True
    )
    assert np.allclose(f_py, f_cpp, atol=1e-12)
    assert np.array_equal(bip_py, bip_cpp)
    assert np.array_equal(bidx_py, bidx_cpp)
    assert np.allclose(blw_py, blw_cpp, atol=1e-12)

    q_pts = rng.uniform(-600.0, 600.0, size=(64, 3)).astype(np.float32)
    nn_py = nearest_nodes_batch(q_pts, graph.coords, use_native=False)
    nn_cpp = nearest_nodes_batch(q_pts, graph.coords, use_native=True)
    assert np.array_equal(nn_py, nn_cpp)

    # Full-round Team-Union Feynman-Kac potential parity
    cfg = MODEL_PRESETS["tiny"]
    env = PhysicalSensorEnvelope(cfg)
    steps, k_team = 12, 5
    team_pos = rng.uniform(-500.0, 500.0, size=(steps, k_team, 3)).astype(np.float32)
    team_yaws = rng.uniform(-180.0, 180.0, size=(steps, k_team)).astype(np.float32)
    team_alive = rng.random((steps, k_team)) > 0.2
    team_flash = (rng.random((steps, k_team)) > 0.85).astype(np.float32) * 1.5
    smokes = [
        rng.uniform(-300.0, 300.0, size=(2, 3)).astype(np.float32)
        if t % 3 == 0
        else np.zeros((0, 3), dtype=np.float32)
        for t in range(steps)
    ]
    sounds = [
        (rng.uniform(-400.0, 400.0, size=(1, 3)).astype(np.float32), ["footstep"])
        if t % 2 == 0
        else (np.zeros((0, 3), dtype=np.float32), [])
        for t in range(steps)
    ]
    pot_py = env.team_potentials_round(
        graph.coords, team_pos, team_yaws, team_alive, team_flash, smokes,
        step_sounds=sounds, use_native=False,
    )
    pot_cpp = env.team_potentials_round(
        graph.coords, team_pos, team_yaws, team_alive, team_flash, smokes,
        step_sounds=sounds, use_native=True,
    )
    assert np.allclose(pot_py, pot_cpp, atol=1e-5)

    # Fused Schrodinger Bridge log_gamma parity
    bridge = NavMeshSchrodingerBridge(graph)
    _, _, lg_py = bridge.forward_backward(pot_py)
    pin_arr = np.full(steps, -1, dtype=np.int32)
    sb_res = sb_sample_round_native(
        graph.indptr, graph.indices, bridge.fwd_log_w,
        bridge.bwd_indptr, bridge.bwd_indices, bridge.bwd_log_w,
        pot_py, pin_nodes_arr=pin_arr, num_samples=16, seed=7, return_log_gamma=True,
    )
    assert sb_res is not None and sb_res[1] is not None
    assert np.allclose(lg_py, sb_res[1], atol=1e-9)

    # Fused occluded crosshair alignment score parity
    p_pos = rng.uniform(-500.0, 500.0, size=(steps, 3)).astype(np.float32)
    p_yaw = rng.uniform(-180.0, 180.0, size=(steps,)).astype(np.float32)
    p_pitch = rng.uniform(-20.0, 20.0, size=(steps,)).astype(np.float32)
    e_trajs = rng.uniform(-500.0, 500.0, size=(65, steps, 3)).astype(np.float32)
    occ = rng.random(steps) > 0.25
    sc_cpp = occluded_align_scores_native(p_pos, p_yaw, p_pitch, e_trajs, occ, use_native=True)
    sc_py = occluded_crosshair_alignment_score(
        p_pos, p_yaw, p_pitch, e_trajs, occ, use_native=False
    )
    assert sc_cpp is not None
    assert np.allclose(sc_cpp, sc_py, atol=1e-5)
    assert native_available() is True
