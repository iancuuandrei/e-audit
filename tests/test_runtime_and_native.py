"""Tests for atomic RNG-exact checkpoints and C++20 + OpenMP native vs NumPy parity."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from e_audit.config import MODEL_PRESETS
from e_audit.models.scorer import NeuralOccludedActionScorer
from e_audit.native.accel import (
    csr_log_transition_step,
    cusum_batch,
    eprocess_max_log_wealth,
    mu_law_quantize_np,
    native_available,
)
from e_audit.physics.navmesh import build_grid_navgraph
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
    assert native_available() is True
