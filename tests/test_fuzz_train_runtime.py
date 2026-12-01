"""Adversarial & fuzz tests for E-AUDIT training, optimizer, models, runtime IO, and notebook."""

from __future__ import annotations

import ast
import importlib.util
import json
import math
import re
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import pytest
import torch

from e_audit.config import MODEL_PRESETS
from e_audit.models.pmbm import Exact5PMBMFilter
from e_audit.models.schrodinger_bridge import (
    JointTeamStrategyBridge,
    KineticNavBridge5V,
    NavMeshSchrodingerBridge,
)
from e_audit.models.scorer import (
    NeuralOccludedActionScorer,
    gro_ecrt_loss,
    occluded_crosshair_alignment_score,
)
from e_audit.optim.muon import HybridNorMuonAdamW, build_hybrid_optimizer, polar_orthogonalize
from e_audit.physics.navmesh import build_grid_navgraph
from e_audit.runtime.checkpointing import (
    CheckpointDigestMismatchError,
    ConfigMismatchError,
    load_latest_verified_checkpoint,
    load_verified_checkpoint,
    receipt_path_for,
    save_atomic_checkpoint,
)
from e_audit.runtime.resilient_io import retry_with_backoff

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_train_script_module() -> ModuleType:
    script_path = REPO_ROOT / "scripts" / "train_gro_scorer.py"
    spec = importlib.util.spec_from_file_location("train_gro_scorer_mod", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------------------
# 1. HybridNorMuonAdamW + polar_orthogonalize + GradScaler compatibility
# ---------------------------------------------------------------------------


def test_polar_orthogonalize_rank1_empty_eps_and_huge_values() -> None:
    # 1xN, Nx1, and 1x1 rank-1 2D tensors produce exact unit-norm finite polar factors
    for shape in ((1, 16), (16, 1), (1, 1)):
        g = torch.randn(shape, dtype=torch.float32) * 3.0
        out = polar_orthogonalize(g, steps=5, eps=1e-7)
        assert out.shape == shape
        assert torch.isfinite(out).all()
        assert abs(float(out.norm().item()) - 1.0) < 1e-4

    # Empty 2D tensor
    empty = torch.empty((0, 8), dtype=torch.float32)
    assert polar_orthogonalize(empty).shape == (0, 8)

    # eps <= 0 and NaN eps never cause div-by-zero or NaN
    g2 = torch.randn(4, 6)
    for bad_eps in (0.0, -1.0, float("nan"), float("inf")):
        out = polar_orthogonalize(g2, steps=5, eps=bad_eps)
        assert torch.isfinite(out).all()

    # Huge finite gradients (1e25) that would overflow x.norm() without rescaling
    huge = torch.full((4, 4), 1e25, dtype=torch.float32)
    out_huge = polar_orthogonalize(huge)
    assert torch.isfinite(out_huge).all()
    assert float(out_huge.abs().max().item()) > 0.0

    # Non-finite gradients return zeros cleanly
    bad_g = torch.tensor([[1.0, float("nan")], [0.0, float("inf")]])
    assert torch.equal(polar_orthogonalize(bad_g), torch.zeros_like(bad_g))

    # Non-2D raises ValueError
    with pytest.raises(ValueError):
        polar_orthogonalize(torch.randn(4))


def test_hybrid_optimizer_gradscaler_closure_wd_clamp_and_overflow_guards() -> None:
    torch.manual_seed(7)
    cfg = MODEL_PRESETS["tiny"]
    model = NeuralOccludedActionScorer(cfg)
    opt = build_hybrid_optimizer(model, adam_lr=1e-3)
    scaler = torch.amp.GradScaler("cpu", enabled=True)

    p = torch.randn(2, 8, cfg.player_feat_dim)
    r_t = torch.randn(2, 8, cfg.rel_enemy_feat_dim)
    r_cf = torch.randn(2, 4, 8, cfg.rel_enemy_feat_dim)
    occ = torch.ones(2, 8)

    # Normal GradScaler step updates weights cleanly
    before = [param.detach().clone() for param in model.parameters()]
    opt.zero_grad(set_to_none=True)
    loss = gro_ecrt_loss(model(p, r_t, occ), model.score_counterfactuals_chunked(p, r_cf, occ))
    scaler.scale(loss).backward()
    scaler.unscale_(opt)
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    scaler.step(opt)
    scaler.update()
    assert all(torch.isfinite(param).all() for param in model.parameters())
    assert any(not torch.equal(a, b) for a, b in zip(before, model.parameters(), strict=True))

    # GradScaler skips step and halves scale on Inf gradient without poisoning optimizer state
    scale_before = scaler.get_scale()
    snapshot = [param.detach().clone() for param in model.parameters()]
    opt.zero_grad(set_to_none=True)
    loss2 = gro_ecrt_loss(model(p, r_t, occ), model.score_counterfactuals_chunked(p, r_cf, occ))
    scaler.scale(loss2).backward()
    first_param = next(iter(model.parameters()))
    assert first_param.grad is not None
    first_param.grad.view(-1)[0] = float("inf")
    scaler.unscale_(opt)
    scaler.step(opt)
    scaler.update()
    assert scaler.get_scale() < scale_before
    assert all(torch.equal(a, b) for a, b in zip(snapshot, model.parameters(), strict=True))

    # Closure support & return value (direct and through GradScaler)
    w_m = torch.nn.Parameter(torch.randn(4, 4))
    w_a = torch.nn.Parameter(torch.randn(4))
    opt2 = HybridNorMuonAdamW([w_m], [w_a], lr=1e-2, eps=-1.0)

    def _closure() -> float:
        opt2.zero_grad()
        val = (w_m.pow(2).sum() + w_a.pow(2).sum())
        val.backward()
        return float(val.item())

    ret = opt2.step(_closure)
    assert isinstance(ret, float) and math.isfinite(ret)

    # lr * wd >= 1.0 clamping: weights must never flip sign or diverge to infinity
    w_pos = torch.nn.Parameter(torch.full((4, 4), 2.0))
    w_ad2d = torch.nn.Parameter(torch.full((4, 4), 2.0))
    opt_wd = HybridNorMuonAdamW(
        [w_pos], [w_ad2d], lr=5.0, muon_lr=5.0, muon_weight_decay=1.0, adam_weight_decay=1.0
    )
    w_pos.grad = torch.zeros_like(w_pos)
    w_ad2d.grad = torch.zeros_like(w_ad2d)
    for _ in range(5):
        opt_wd.step()
    assert torch.isfinite(w_pos).all() and (w_pos > 0.0).all()
    assert torch.isfinite(w_ad2d).all() and (w_ad2d > 0.0).all()

    # AdamW branch overflow-squaring guard (g=1e25 -> g^2=inf must NOT poison m, v, or p!)
    w_ov = torch.nn.Parameter(torch.ones(4))
    opt_ov = HybridNorMuonAdamW([], [w_ov], lr=1e-3)
    w_ov.grad = torch.full_like(w_ov, 1e25)
    opt_ov.step()
    assert torch.isfinite(w_ov).all()
    assert torch.equal(w_ov, torch.ones(4))
    assert torch.isfinite(opt_ov.state[w_ov]["v"]).all()

    # Non-2D tensor passed to muon_params raises ValueError
    with pytest.raises(ValueError):
        HybridNorMuonAdamW([torch.nn.Parameter(torch.ones(4))], [])


# ---------------------------------------------------------------------------
# 2. Checkpointing, backup ring, GradScaler state, and resilient_io
# ---------------------------------------------------------------------------


def test_checkpoint_scaler_state_corrupt_receipt_and_backup_fallback(tmp_path: Path) -> None:
    cfg = MODEL_PRESETS["tiny"]
    m1 = NeuralOccludedActionScorer(cfg)
    o1 = build_hybrid_optimizer(m1, adam_lr=1e-3)
    sc1 = torch.amp.GradScaler("cpu", enabled=True, init_scale=1234.0)
    sc1.load_state_dict(
        {
            "scale": 1234.0,
            "growth_factor": 2.0,
            "backoff_factor": 0.5,
            "growth_interval": 2000,
            "_growth_tracker": 7,
        }
    )

    primary = tmp_path / "latest.pt"
    backup = tmp_path / "latest.prev.pt"

    # Save step 2, then save step 4 rotating step 2 into latest.prev.pt
    save_atomic_checkpoint(
        primary, model=m1, optimizer=o1, cfg=cfg, step=2, epoch=1, scaler=sc1, backup_path=backup
    )
    assert primary.is_file() and not backup.is_file()

    sc1.load_state_dict(
        {
            "scale": 4321.0,
            "growth_factor": 2.0,
            "backoff_factor": 0.5,
            "growth_interval": 2000,
            "_growth_tracker": 11,
        }
    )
    save_atomic_checkpoint(
        primary, model=m1, optimizer=o1, cfg=cfg, step=4, epoch=1, scaler=sc1, backup_path=backup
    )
    assert primary.is_file() and backup.is_file()
    assert receipt_path_for(backup).is_file()

    # Restore scaler state cleanly from primary
    m2 = NeuralOccludedActionScorer(cfg)
    o2 = build_hybrid_optimizer(m2, adam_lr=1e-3)
    sc2 = torch.amp.GradScaler("cpu", enabled=True, init_scale=65536.0)
    loaded = load_verified_checkpoint(primary, model=m2, optimizer=o2, cfg=cfg, scaler=sc2)
    assert loaded["step"] == 4
    assert sc2.get_scale() == pytest.approx(4321.0)
    assert sc2.state_dict()["_growth_tracker"] == 11

    # Corrupt receipt JSON raises CheckpointDigestMismatchError (not raw JSONDecodeError)
    receipt_path_for(primary).write_text("{truncated_json", encoding="utf-8")
    with pytest.raises(CheckpointDigestMismatchError):
        load_verified_checkpoint(primary, model=m2, optimizer=o2, cfg=cfg)

    # load_latest_verified_checkpoint automatically falls back to healthy backup (step 2)
    sc3 = torch.amp.GradScaler("cpu", enabled=True, init_scale=65536.0)
    with pytest.warns(RuntimeWarning, match="falling back to backup"):
        fb = load_latest_verified_checkpoint(
            primary, backup=backup, model=m2, optimizer=o2, cfg=cfg, scaler=sc3
        )
    assert fb["step"] == 2
    assert Path(fb["loaded_from"]) == backup
    assert sc3.get_scale() == pytest.approx(1234.0)
    assert sc3.state_dict()["_growth_tracker"] == 7

    # Saving over a corrupted primary must NOT overwrite the healthy backup with the corrupt primary
    primary.write_bytes(b"corrupt_bytes")
    save_atomic_checkpoint(
        primary, model=m1, optimizer=o1, cfg=cfg, step=6, epoch=1, scaler=sc1, backup_path=backup
    )
    bak_check = load_verified_checkpoint(backup, model=m2, cfg=cfg)
    assert bak_check["step"] == 2  # healthy step-2 backup preserved!

    # ConfigMismatchError must NOT be swallowed by fallback
    with pytest.raises(ConfigMismatchError):
        load_latest_verified_checkpoint(
            primary, backup=backup, model=m2, cfg=MODEL_PRESETS["fast_1m"]
        )


def test_retry_with_backoff_never_catches_interrupt_or_exit_and_supports_jitter(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = 0

    def _raise_kb() -> None:
        nonlocal calls
        calls += 1
        raise KeyboardInterrupt("user interrupt")

    with pytest.raises(KeyboardInterrupt):
        retry_with_backoff(_raise_kb, max_attempts=5, base_delay_sec=0.0)
    assert calls == 1

    calls_exit = 0

    def _raise_exit() -> None:
        nonlocal calls_exit
        calls_exit += 1
        raise SystemExit(2)

    with pytest.raises(SystemExit):
        retry_with_backoff(_raise_exit, max_attempts=5, base_delay_sec=0.0)
    assert calls_exit == 1

    # Transient failures retry with jittered positive delays
    sleeps: list[float] = []
    monkeypatch.setattr("e_audit.runtime.resilient_io.time.sleep", sleeps.append)
    attempt_num = 0

    def _flaky() -> str:
        nonlocal attempt_num
        attempt_num += 1
        if attempt_num < 3:
            raise OSError("transient Drive FUSE glitch")
        return "ok"

    assert retry_with_backoff(_flaky, max_attempts=4, base_delay_sec=0.5, jitter=0.25) == "ok"
    assert len(sleeps) == 2
    assert 0.35 <= sleeps[0] <= 0.65
    assert 0.70 <= sleeps[1] <= 1.30


# ---------------------------------------------------------------------------
# 3. train_gro_scorer.py infinite-NaN circuit breaker, backup resume, & guards
# ---------------------------------------------------------------------------


def test_train_script_infinite_nan_abort_and_corrupt_latest_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mod = _load_train_script_module()

    # 1. Infinite NaN loss loop MUST abort cleanly after max_consecutive_nonfinite
    out_nan = tmp_path / "nan_run"
    monkeypatch.setattr(mod, "gro_ecrt_loss", lambda s_t, s_c: torch.tensor(float("nan")))
    summary_nan = mod.main(
        [
            "--preset", "tiny",
            "--steps", "20",
            "--batch-size", "2",
            "--seq-len", "8",
            "--num-cf", "4",
            "--cf-chunk-size", "2",
            "--max-consecutive-nonfinite", "5",
            "--resume", "none",
            "--out-dir", str(out_nan),
        ]
    )
    assert summary_nan["aborted_nonfinite"] is True
    assert summary_nan["skipped_nonfinite_steps"] == 5
    assert summary_nan["final_step"] == 0
    assert summary_nan["diagnostic_checkpoint"] is not None
    assert Path(summary_nan["diagnostic_checkpoint"]).is_file()
    assert (out_nan / "train_summary.json").is_file()

    # Restore real loss for resume & backup ring test
    monkeypatch.setattr(mod, "gro_ecrt_loss", gro_ecrt_loss)

    # 2. Backup ring: train 4 steps (save-every 2 -> step 2 in prev, step 4 in latest),
    #    corrupt latest.pt, resume --resume auto --steps 6 -> recovers from latest.prev.pt!
    out_ring = tmp_path / "ring_run"
    s1 = mod.main(
        [
            "--preset", "tiny",
            "--steps", "4",
            "--batch-size", "2",
            "--seq-len", "8",
            "--num-cf", "4",
            "--cf-chunk-size", "2",
            "--warmup-steps", "10",  # warmup_steps >= total_steps guard!
            "--save-every", "2",
            "--resume", "none",
            "--out-dir", str(out_ring),
        ]
    )
    assert s1["final_step"] == 4
    latest = out_ring / "latest.pt"
    prev = out_ring / "latest.prev.pt"
    assert latest.is_file() and prev.is_file()

    # Corrupt latest.pt bytes completely
    latest.write_bytes(b"drive_fuse_truncated_garbage")
    with pytest.warns(RuntimeWarning, match="falling back to backup"):
        s2 = mod.main(
            [
                "--preset", "tiny",
                "--steps", "6",
                "--batch-size", "2",
                "--seq-len", "8",
                "--num-cf", "4",
                "--cf-chunk-size", "2",
                "--save-every", "2",
                "--resume", "auto",
                "--out-dir", str(out_ring),
            ]
        )
    assert s2["start_step"] == 2
    assert s2["final_step"] == 6
    assert Path(s2["resumed_from"]) == prev

    # 3. steps <= start_step guard (resuming step 6 with --steps 3 does nothing cleanly)
    s3 = mod.main(
        [
            "--preset", "tiny",
            "--steps", "3",
            "--batch-size", "2",
            "--seq-len", "8",
            "--num-cf", "4",
            "--resume", "auto",
            "--out-dir", str(out_ring),
        ]
    )
    assert s3["start_step"] == 6 and s3["final_step"] == 6

    # 4. Invalid CLI parameters raise ValueError
    for bad_flag in (
        ["--batch-size", "0"],
        ["--num-cf", "0"],
        ["--steps", "0"],
        ["--seq-len", "0"],
        ["--lr=-1e-3"],
        ["--warmup-steps=-1"],
    ):
        with pytest.raises(ValueError):
            mod.main(["--preset", "tiny", "--out-dir", str(tmp_path / "bad"), *bad_flag])

    # 5. Simulated OOM halves cf_chunk_size and recovers cleanly
    out_oom = tmp_path / "oom_run"
    orig_chunked = NeuralOccludedActionScorer.score_counterfactuals_chunked
    oom_calls = 0

    def _flaky_oom(
        self: NeuralOccludedActionScorer,
        player_feats: torch.Tensor,
        rel_cf_feats: torch.Tensor,
        occluded_mask: torch.Tensor,
        *,
        chunk_size: int = 16,
        max_seq_len: int = 512,
    ) -> torch.Tensor:
        nonlocal oom_calls
        if chunk_size > 2:
            oom_calls += 1
            raise torch.OutOfMemoryError("Simulated CUDA OOM")
        out: torch.Tensor = orig_chunked(
            self,
            player_feats,
            rel_cf_feats,
            occluded_mask,
            chunk_size=chunk_size,
            max_seq_len=max_seq_len,
        )
        return out

    monkeypatch.setattr(NeuralOccludedActionScorer, "score_counterfactuals_chunked", _flaky_oom)
    s_oom = mod.main(
        [
            "--preset", "tiny",
            "--steps", "2",
            "--batch-size", "2",
            "--seq-len", "8",
            "--num-cf", "4",
            "--cf-chunk-size", "8",
            "--resume", "none",
            "--out-dir", str(out_oom),
        ]
    )
    assert oom_calls >= 1
    assert s_oom["final_step"] == 2


# ---------------------------------------------------------------------------
# 4. scorer.py adversarial edge cases
# ---------------------------------------------------------------------------


def test_occluded_crosshair_alignment_and_neural_scorer_edge_cases() -> None:
    # Geometric scorer: K=0, T=0, all-False mask, NaN/Inf inputs, huge coordinates
    for use_native in (False, True):
        s_k0 = occluded_crosshair_alignment_score(
            np.zeros((4, 3), dtype=np.float32),
            np.zeros(4, dtype=np.float32),
            np.zeros(4, dtype=np.float32),
            np.zeros((0, 4, 3), dtype=np.float32),
            np.ones(4, dtype=np.bool_),
            use_native=use_native,
        )
        assert s_k0.shape == (0,)

        s_t0 = occluded_crosshair_alignment_score(
            np.zeros((0, 3), dtype=np.float32),
            np.zeros(0, dtype=np.float32),
            np.zeros(0, dtype=np.float32),
            np.zeros((5, 0, 3), dtype=np.float32),
            np.zeros(0, dtype=np.bool_),
            use_native=use_native,
        )
        assert s_t0.shape == (5,) and np.all(s_t0 == 0.0)

        p_pos = np.array(
            [[0.0, 0.0, 0.0], [np.nan, 0.0, 0.0], [np.inf, 1.0, 0.0]], dtype=np.float32
        )
        p_yaw = np.array([0.0, np.nan, 0.0], dtype=np.float32)
        p_pitch = np.array([0.0, 0.0, np.inf], dtype=np.float32)
        e_tr = np.array(
            [
                [[200.0, 0.0, 0.0], [200.0, 0.0, 0.0], [200.0, 0.0, 0.0]],
                [[np.nan, 0.0, 0.0], [np.inf, 0.0, 0.0], [1e30, 1e30, 0.0]],
            ],
            dtype=np.float32,
        )
        sc = occluded_crosshair_alignment_score(
            p_pos, p_yaw, p_pitch, e_tr, np.ones(3, dtype=np.bool_), use_native=use_native
        )
        assert sc.shape == (2,) and np.all(np.isfinite(sc))
        assert sc[0] > 0.0 and sc[1] == 0.0

    with pytest.raises(ValueError):
        occluded_crosshair_alignment_score(
            np.zeros((2, 3), dtype=np.float32),
            np.zeros(2, dtype=np.float32),
            np.zeros(2, dtype=np.float32),
            np.zeros((2, 2, 3), dtype=np.float32),
            np.ones(2, dtype=np.bool_),
            sharpness_deg=0.0,
        )

    # NeuralOccludedActionScorer: M=0, T=0, B=0, all-zero mask, NaN/Inf, AMP bfloat16, grad flow
    cfg = MODEL_PRESETS["tiny"]
    model = NeuralOccludedActionScorer(cfg)

    # M == 0
    p = torch.randn(2, 6, cfg.player_feat_dim)
    r_t = torch.randn(2, 6, cfg.rel_enemy_feat_dim)
    r_cf0 = torch.empty(2, 0, 6, cfg.rel_enemy_feat_dim)
    occ = torch.ones(2, 6)
    s_cf0 = model.score_counterfactuals_chunked(p, r_cf0, occ)
    assert s_cf0.shape == (2, 0)
    loss_m0 = gro_ecrt_loss(model(p, r_t, occ), s_cf0)
    assert torch.isfinite(loss_m0) and float(loss_m0.item()) == pytest.approx(0.0)
    model.zero_grad()
    loss_m0.backward()
    assert all(
        param.grad is None or torch.isfinite(param.grad).all() for param in model.parameters()
    )

    # T == 0 and B == 0 with backward()
    for bsz, seq_len in ((2, 0), (0, 6), (0, 0)):
        pt = torch.randn(bsz, seq_len, cfg.player_feat_dim)
        rt = torch.randn(bsz, seq_len, cfg.rel_enemy_feat_dim)
        rc = torch.randn(bsz, 3, seq_len, cfg.rel_enemy_feat_dim)
        om = torch.ones(bsz, seq_len)
        st = model(pt, rt, om)
        sc_out = model.score_counterfactuals_chunked(pt, rc, om)
        assert st.shape == (bsz,) and sc_out.shape == (bsz, 3)
        l_empty = gro_ecrt_loss(st, sc_out)
        assert torch.isfinite(l_empty)
        model.zero_grad()
        l_empty.backward()

    # All-zero occluded_mask and NaN/Inf mask + NaN/Inf features
    p_bad = torch.randn(2, 8, cfg.player_feat_dim)
    p_bad[0, 0, 0] = float("nan")
    p_bad[1, 3, 2] = float("inf")
    r_bad = torch.randn(2, 8, cfg.rel_enemy_feat_dim)
    r_bad[0, 2, 1] = float("-inf")
    rc_bad = torch.randn(2, 4, 8, cfg.rel_enemy_feat_dim)
    rc_bad[0, 1, 2, 0] = float("nan")
    for mask_bad in (
        torch.zeros(2, 8),
        torch.tensor([[float("nan")] * 8, [float("inf"), float("-inf"), -5.0, 2.0, 0, 1, 1, 0]]),
    ):
        model.zero_grad()
        st = model(p_bad, r_bad, mask_bad)
        sc_b = model.score_counterfactuals_chunked(p_bad, rc_bad, mask_bad, chunk_size=2)
        loss_b = gro_ecrt_loss(st, sc_b)
        assert torch.isfinite(st).all() and torch.isfinite(sc_b).all() and torch.isfinite(loss_b)
        loss_b.backward()
        assert all(
            param.grad is None or torch.isfinite(param.grad).all() for param in model.parameters()
        )

    # AMP bfloat16 autocast + float16 input dtype + grad flow sanity
    model.zero_grad()
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        st_amp = model(p, r_t, occ)
        sc_amp = model.score_counterfactuals_chunked(
            p, torch.randn(2, 4, 6, cfg.rel_enemy_feat_dim), occ, chunk_size=2
        )
        loss_amp = gro_ecrt_loss(st_amp, sc_amp)
    assert torch.isfinite(loss_amp)
    loss_amp.backward()
    grad_norms = [
        float(param.grad.norm().item())
        for param in model.parameters()
        if param.grad is not None
    ]
    assert len(grad_norms) > 0 and max(grad_norms) > 0.0

    # gro_ecrt_loss with NaN/Inf direct inputs
    l_nan = gro_ecrt_loss(
        torch.tensor([float("nan"), float("inf")], requires_grad=True),
        torch.tensor([[float("-inf"), 1.0], [float("nan"), float("inf")]], requires_grad=True),
    )
    assert torch.isfinite(l_nan)
    l_nan.backward()


# ---------------------------------------------------------------------------
# 5. schrodinger_bridge.py & pmbm.py edge cases
# ---------------------------------------------------------------------------


def test_schrodinger_bridge_kinetic_and_joint_edge_cases(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Disconnected 2-room graph separated by impenetrable wall
    wall = np.zeros((5, 5), dtype=np.bool_)
    wall[2, :] = True
    g = build_grid_navgraph(5, 5, spacing_units=100.0, wall_mask=wall)
    v = g.num_nodes
    b = NavMeshSchrodingerBridge(g)

    left_node = int(np.where(g.coords[:, 0] < 0.0)[0][0])
    right_node = int(np.where(g.coords[:, 0] > 0.0)[0][0])

    # T == 0 and T == 1 across solvers
    la0, lb0, lg0 = b.forward_backward(np.zeros((0, v), dtype=np.float64))
    assert la0.shape == (0, v) and lb0.shape == (0, v) and lg0.shape == (0, v)
    n0, x0, g0 = b.sample_counterfactual_trajectories(
        np.zeros((0, v), dtype=np.float64), num_samples=8
    )
    assert n0.shape == (8, 0) and x0.shape == (8, 0, 3) and g0.shape == (0, v)

    for solver in ("rabiner", "log"):
        for causal in (False, True):
            n1, x1, g1 = b.sample_counterfactual_trajectories(
                np.zeros((1, v), dtype=np.float64),
                num_samples=6,
                pin_nodes={0: left_node, -1: 0, 99: 0},
                causal_only=causal,
                solver=solver,
            )
            assert n1.shape == (6, 1) and x1.shape == (6, 1, 3) and g1.shape == (1, v)
            assert np.all((n1 >= 0) & (n1 < v)) and np.all(np.isfinite(g1))

    # Extreme/NaN/+inf/-inf potentials + out-of-range pins + disconnected jump pins + bad prior
    bad_pots = [
        np.full((6, v), np.inf, dtype=np.float64),
        np.full((6, v), -np.inf, dtype=np.float64),
        np.full((6, v), np.nan, dtype=np.float64),
        np.full((6, v), 1e300, dtype=np.float64),
        np.full((6, v), -1e300, dtype=np.float64),
    ]
    bad_prior = np.full(v, -np.inf, dtype=np.float64)
    bad_prior[0] = np.nan
    bad_pins = {-2: 0, 0: left_node, 1: right_node, 2: -5, 3: v + 100, 999: 0}

    for pot in bad_pots:
        la, lb, lg = b.forward_backward(pot, pin_nodes=bad_pins, prior_log_prob=bad_prior)
        assert np.all(np.isfinite(la)) and np.all(np.isfinite(lb)) and np.all(np.isfinite(lg))
        nt, xt, lg_s = b.sample_counterfactual_trajectories(
            pot, num_samples=8, pin_nodes=bad_pins, prior_log_prob=bad_prior, causal_only=False
        )
        assert nt.shape == (8, 6) and xt.shape == (8, 6, 3)
        assert np.all((nt >= 0) & (nt < v)) and np.all(np.isfinite(lg_s))

    # Exercise pure-Python fallback path (both causal_only=True and False)
    monkeypatch.setattr(
        "e_audit.models.schrodinger_bridge.sb_rabiner_sample_round_native", lambda *a, **k: None
    )
    monkeypatch.setattr(
        "e_audit.models.schrodinger_bridge.sb_sample_round_native", lambda *a, **k: None
    )
    for causal in (False, True):
        nt_py, xt_py, lg_py = b.sample_counterfactual_trajectories(
            np.full((5, v), np.inf, dtype=np.float64),
            num_samples=6,
            pin_nodes=bad_pins,
            prior_log_prob=bad_prior,
            causal_only=causal,
        )
        assert nt_py.shape == (6, 5) and xt_py.shape == (6, 5, 3)
        assert np.all((nt_py >= 0) & (nt_py < v)) and np.all(np.isfinite(lg_py))

    # KineticNavBridge5V on disconnected graph, dt=0, large dt, NaN/negative state
    kb = KineticNavBridge5V(g)
    st_bad = np.zeros(kb.n_states, dtype=np.float64)
    st_bad[0] = 1.0
    st_bad[1] = np.nan
    st_bad[2] = -0.5
    nxt0 = kb.propagate_step(st_bad, dt_sec=0.0)
    assert np.all(nxt0 >= 0.0) and abs(float(nxt0.sum()) - 1.0) < 1e-12
    nxt_big = kb.propagate_step(st_bad, dt_sec=4.0, order_p=5)
    assert np.all(np.isfinite(nxt_big)) and np.all(nxt_big >= 0.0)
    assert abs(float(nxt_big.sum()) - 1.0) < 1e-3
    assert abs(float(kb.marginal_over_nodes(nxt_big).sum()) - 1.0) < 1e-3

    with pytest.raises(ValueError):
        kb.propagate_step(st_bad, dt_sec=-0.1)

    # JointTeamStrategyBridge: num_enemies=0, T=0, T=1, NaN site_affinity, +inf potentials
    xi_bad = np.linspace(-1.0, 1.0, v, dtype=np.float32)
    xi_bad[0] = np.nan
    xi_bad[1] = np.inf
    jb = JointTeamStrategyBridge(g, xi_bad)

    jn0, jx0, post0 = jb.sample_joint_team_counterfactuals(
        np.zeros((4, v), dtype=np.float64), num_enemies=0, num_samples=8
    )
    assert jn0.shape == (8, 0, 4) and jx0.shape == (8, 0, 4, 3)
    assert abs(sum(post0.values()) - 1.0) < 1e-9

    jn_t0, jx_t0, post_t0 = jb.sample_joint_team_counterfactuals(
        np.zeros((0, v), dtype=np.float64), num_enemies=3, num_samples=4
    )
    assert jn_t0.shape == (4, 3, 0) and jx_t0.shape == (4, 3, 0, 3)
    assert abs(sum(post_t0.values()) - 1.0) < 1e-9

    jn_inf, jx_inf, post_inf = jb.sample_joint_team_counterfactuals(
        np.full((2, v), np.inf, dtype=np.float64), num_enemies=2, num_samples=4
    )
    assert jn_inf.shape == (4, 2, 2) and jx_inf.shape == (4, 2, 2, 3)
    assert all(math.isfinite(val) for val in post_inf.values())
    assert abs(sum(post_inf.values()) - 1.0) < 1e-9


def test_pmbm_degenerate_matrices_and_audibility_bounds() -> None:
    flt = Exact5PMBMFilter(max_enemies=5)

    for n in range(1, 6):
        degenerate_cases = [
            np.full((n, n), -np.inf, dtype=np.float64),
            np.full((n, n), np.inf, dtype=np.float64),
            np.full((n, n), np.nan, dtype=np.float64),
            np.full((n, n), 1e300, dtype=np.float64),
            np.full((n, n), -1e300, dtype=np.float64),
        ]
        # Mixed valid diagonal + NaN/-inf off-diagonal
        diag_mix = np.full((n, n), np.nan, dtype=np.float64)
        np.fill_diagonal(diag_mix, 0.0)
        degenerate_cases.append(diag_mix)

        for mat in degenerate_cases:
            p_perm, marg = flt.exact_association_posteriors(mat)
            assert np.all(np.isfinite(p_perm)) and abs(float(p_perm.sum()) - 1.0) < 1e-8
            assert np.all(np.isfinite(marg))
            assert np.allclose(marg.sum(axis=0), 1.0, atol=1e-6)
            assert np.allclose(marg.sum(axis=1), 1.0, atol=1e-6)

        batch = np.stack(degenerate_cases, axis=0)
        for use_native in (False, True):
            m_batch = flt.exact_association_marginals_batch(batch, use_native=use_native)
            assert m_batch.shape == (len(degenerate_cases), n, n)
            assert np.all(np.isfinite(m_batch))
            assert np.allclose(m_batch.sum(axis=-1), 1.0, atol=1e-6)
            assert np.allclose(m_batch.sum(axis=-2), 1.0, atol=1e-6)

        # Empty batch B == 0
        empty_b = np.empty((0, n, n), dtype=np.float64)
        assert flt.exact_association_marginals_batch(empty_b).shape == (0, n, n)

    # Invalid shapes raise ValueError
    for bad_shape in ((0, 0), (6, 6), (2, 3)):
        with pytest.raises(ValueError):
            flt.exact_association_posteriors(np.zeros(bad_shape, dtype=np.float64))

    # audibility_prob outside [0, 1] and corrupt prev_mode_probs
    bad_priors = [
        np.array([1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0]),
        np.array([0.0, 0.0, 0.0]),
        np.array([np.nan, -1.0, np.inf]),
    ]
    for prev in bad_priors:
        for aud in (-2.0, -np.inf, 0.0, 1.0, 2.5, np.inf, np.nan):
            for heard in (False, True):
                post = flt.update_imm_mode_with_silence(
                    prev, footstep_heard=heard, audibility_prob=aud
                )
                assert post.shape == (3,)
                assert np.all(np.isfinite(post)) and np.all(post >= 0.0)
                assert abs(float(post.sum()) - 1.0) < 1e-9


# ---------------------------------------------------------------------------
# 6. Colab notebook JSON validity, AST validity, & zero hardcoded local paths
# ---------------------------------------------------------------------------


def test_colab_notebook_json_ast_and_portability() -> None:
    nb_path = REPO_ROOT / "notebooks" / "00_colab_real_data_e_audit.ipynb"
    raw = nb_path.read_text(encoding="utf-8")
    nb: dict[str, Any] = json.loads(raw)

    assert nb.get("nbformat") == 4
    cells = nb.get("cells")
    assert isinstance(cells, list) and len(cells) >= 4

    local_path_pattern = re.compile(r"([A-Za-z]:\\|/Users/|/home/|\\Users\\)")
    combined_code = []
    for idx, cell in enumerate(cells):
        assert cell.get("cell_type") in ("markdown", "code")
        src_lines = cell.get("source")
        assert isinstance(src_lines, list) and all(isinstance(s, str) for s in src_lines)
        src = "".join(src_lines)
        assert not local_path_pattern.search(src), f"Hardcoded local path found in cell {idx}"
        if cell["cell_type"] == "code":
            assert "outputs" in cell and isinstance(cell["outputs"], list)
            # Every code cell must be valid Python (no raw unguarded shell magics)
            ast.parse(src)
            combined_code.append(src)

    full_code = "\n".join(combined_code)
    assert "torch.cuda.is_available()" in full_code
    assert "google.colab" in full_code and "drive" in full_code
    assert "GH_TOKEN" in full_code and "userdata" in full_code
    assert "--resume" in full_code
